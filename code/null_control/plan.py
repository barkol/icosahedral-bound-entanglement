"""Hardware plan of the NULL CONTROL: the multi-copy protocol of the article (product-vector gap) applied with the same
design, calibration, template, tiles, DD and multiplexing as the rho_ico job db12j6p4b8bs73aaofa0, to the separable
target rho0 = Pi_R/4 (target_null.py; F = 0 exactly), ONE job on ibm_aachen. Copy of two_copy_experiment/plan.py
with: members() of the null target, job tags protF0-*, PUBLIC_HASH.txt (public timestamp), extra hashed inputs.

  --dry-run [--offline] [--odswiez-target]
        tiles re-checked against the snapshot, ISA circuits (template ISA per slot type, remapped to every tile,
        staggered XY4 DD per wide circuit, dd_ab.check_pair), ISA checks, budget, service.usage() (read only, unless
        --offline). -> plan/plan.json, plan/plan.qpy, plan/plan_record.json. The plan hash covers: circuits, shots,
        design, parameters.PARAMS, README.md (part above the end marker of the analysis plan), analysis.py,
        data/probes.json, data/template.json, data/tiles.json, data/ensemble_null.npz. Writes PUBLIC_HASH.txt.
  --simulate
        exact ideal check: the marginal of EVERY tile in EVERY wide circuit equals the distribution of the single-tile
        LOGICAL circuit of its slot type to 1e-9 (read-out calibration circuits: the intended pattern).
        -> plan/sim_status.json (resumable, checkpoint every 20 s)
  --submit --symulacja-ok --zgoda-KB (--hash-publiczny URL | --bez-publicznego-hasha)
        refuses unless: PUBLIC_HASH.txt holds the plan hash; git status of this directory is clean and plan files are tracked (commit hash -> job tags),
        plan hash re-verified (incl. README/analysis.py/params), ideal check ok for this hash, tiles still pass the
        filters at the live calibration, live service.usage() remaining >= conservative estimate + 15 s, no job with
        the plan tag exists. state.json written right after run().
  --odbierz [--czekaj S]
        results -> results/<job_id>.npz (K9[c, t, 32], K4[c, u, 16]) + results/<job_id>.json (metrics, usage).
Nothing is submitted without --submit --symulacja-ok --zgoda-KB."""
import argparse, collections, datetime as dt, hashlib, io, json, math, subprocess, sys, time
import numpy as np
from common import (HERE, DANE, PLAN, WYNIKI, LOGI, REPO, INSTANCE, BACKEND, MARGINES_S, US_KONS, OVH, US_FIT_AACHEN,
                     atomic_json, log_to, sha256_file, sha256_bytes, czas_kons, czas_fit, load_target, import_dd,
                     import_feas, MUX, members)
from parameters import PARAMS
import design as PR
import circuits as OB

STAN = HERE / "state.json"
MARKER = "<!-- END OF ANALYSIS PLAN -->"
NATIVE = {"rz", "sx", "x", "cz", "measure", "delay"}
log = log_to(LOGI / "plan.log")


# ----------------------------------------------------------------------------------------------- IBM (read only)
def service():
    from qiskit_ibm_runtime import QiskitRuntimeService
    try:
        return QiskitRuntimeService(name=INSTANCE)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"BLAD: konto '{INSTANCE}' niedostepne ({type(e).__name__}: {e})")


def usage(svc):
    u = svc.usage()
    return dict(consumed=float(u.get("usage_consumed_seconds", float("nan"))), limit=u.get("usage_limit_seconds"),
                remaining=float(u.get("usage_remaining_seconds", 0.0)),
                raw={k: v for k, v in u.items() if k != "instance_id"})


# ----------------------------------------------------------------------------------------------- analysis plan
def plan_text_bytes():
    p = HERE / "README.md"
    if not p.exists():
        raise SystemExit("ERROR: missing README.md (analysis plan)")
    txt = p.read_text()
    if MARKER not in txt:
        raise SystemExit(f"ERROR: README.md without marker {MARKER}")
    return txt.split(MARKER)[0].encode()


def hashed_inputs():
    return dict(params=PARAMS, readme_plan_text_sha256=sha256_bytes(plan_text_bytes()),
                analiza_sha256=sha256_file(HERE / "analysis.py"), sondy_sha256=sha256_file(DANE / "probes.json"),
                szablon_sha256=sha256_file(DANE / "template.json"), kafelki_sha256=sha256_file(DANE / "tiles.json"),
                zespol_zerowy_sha256=sha256_file(DANE / "ensemble_null.npz"),
                cel_zerowy_sha256=sha256_file(HERE / "target_null.py"))


def canon_hash(circs, shots, design, inputs):
    h = hashlib.sha256()
    for c in circs:
        h.update(c.name.encode())
        for ins in c.data:
            op = ins.operation
            h.update(repr((op.name, [c.find_bit(q).index for q in ins.qubits], [c.find_bit(x).index for x in ins.clbits],
                           [round(float(p), 12) for p in op.params])).encode())
    h.update(json.dumps(shots).encode())
    h.update(json.dumps(design, sort_keys=True).encode())
    h.update(json.dumps(inputs, sort_keys=True, default=str).encode())
    return h.hexdigest()


def load_plan(strict=True):
    """strict=False (simulation only): checks plan.qpy against plan.json, not the analysis plan inputs."""
    from qiskit import qpy
    pj = PLAN / "plan.json"
    if not pj.exists():
        raise SystemExit("ERROR: no plan (first --dry-run)")
    plan = json.load(open(pj))
    raw = (PLAN / "plan.qpy").read_bytes()
    if hashlib.sha256(raw).hexdigest() != plan["qpy_sha256"]:
        raise SystemExit("BLAD: plan.qpy zmieniony (sha256)")
    circs = qpy.load(io.BytesIO(raw))
    if not strict:
        return plan, circs
    inputs = hashed_inputs()
    if inputs != plan["hashed_inputs"]:
        diff = [k for k in inputs if inputs[k] != plan["hashed_inputs"].get(k)]
        raise SystemExit(f"ERROR: plan_record inputs changed since dry-run: {diff} -> new --dry-run")
    if canon_hash(circs, plan["shots"], plan["design"], inputs) != plan["plan_hash"]:
        raise SystemExit("ERROR: plan.qpy hash does not match canonical hash")
    return plan, circs


# ----------------------------------------------------------------------------------------------- tiles
def check_tiles(t, K):
    import tiles9 as KF
    bad, rows = [], []
    for kind, lst in (("9", K["kafelki9"]), ("4", K["kafelki4"])):
        for tile in lst:
            okq = all(KF.qubit_ok(t, q) for q in tile)
            S = set(tile)
            cz = sorted({(min(a, b), max(a, b)): KF.cz_err(t, a, b) for a in S for b in KF.graph(t)[a] if b in S}.items())
            ok = okq and all(e < KF.CZ_MAX for _, e in cz)
            rows.append(dict(kind=kind, tile=tile, ok=ok, cz_max=max(e for _, e in cz),
                             ro=[t["measure"][(q,)].error for q in tile]))
            if not ok:
                bad.append(tile)
    return bad, rows


# ----------------------------------------------------------------------------------------------- templates
def state_vec(name, probe, S, V):
    if name.startswith("m"):
        return V[:, int(name[1])]
    return S["probes"][probe]["chi"][name]


def logical_circuit(key, S, V):
    d = PR.parse(key)
    P = S["probes"][d["probe"]]
    if d["k"] == 2:
        x, y = d["states"]
        return OB.circ2(state_vec(x, d["probe"], S, V), state_vec(y, d["probe"], S, V), P["a"], P["b"], name=key,
                        flip=d["flip"])
    return OB.circ1(state_vec(d["states"][0], d["probe"], S, V), P["a"], P["b"], name=key)


def ideal_value(key, S, V):
    d = PR.parse(key)
    P = S["probes"][d["probe"]]
    if d["k"] == 2:
        x, y = d["states"]
        return OB.ideal_value2(state_vec(x, d["probe"], S, V), state_vec(y, d["probe"], S, V), P["a"], P["b"])
    return OB.ideal_value1(state_vec(d["states"][0], d["probe"], S, V), P["a"], P["b"])


def template_isa(key, S, V, tmpl, K, adj, t):
    """ISA of the slot type on the template tile: list of (op, template-physical qubits, local clbits),
    plus the core signature (instructions after the barrier) and the CZ count."""
    from qiskit import transpile
    from qiskit.transpiler import CouplingMap
    import tiles9 as KF
    qc = logical_circuit(key, S, V)
    if PR.parse(key)["k"] == 2:
        roles = tmpl["template"]["roles"]
        lay = KF.logical_layout(roles)
        seed = 20261004 + tmpl["template"]["seed"]
    else:
        p = K["kafelki4"][0]
        roles = list(p)
        lay = [p[1], p[0], p[2], p[3]]
        seed = 20261004
    Sset = set(roles)
    edges = [(a, b) for a in Sset for b in adj[a] if b in Sset]
    tq = transpile(qc, coupling_map=CouplingMap(edges), basis_gates=["rz", "sx", "x", "cz"], optimization_level=3,
                   initial_layout=lay, seed_transpiler=seed)
    ins, core, seen_barrier = [], [], False
    for it in tq.data:
        nm = it.operation.name
        qs = [tq.find_bit(q).index for q in it.qubits]
        if nm == "barrier":
            seen_barrier = True
            continue
        if nm == "delay":
            continue
        if not set(qs) <= Sset:
            raise AssertionError(f"{key}: instruction {nm}{qs} outside template")
        if nm not in NATIVE:
            raise AssertionError(f"{key}: nienatywna {nm}")
        cl = [tq.find_bit(c).index for c in it.clbits]
        ins.append((it.operation, qs, cl))
        if seen_barrier:
            core.append((nm, tuple(qs), tuple(cl), tuple(round(float(x), 10) for x in it.operation.params)))
    if not seen_barrier:
        raise AssertionError(f"{key}: transpilation removed barrier")
    mq = {cl[0]: qs[0] for op, qs, cl in ins if op.name == "measure"}
    mpos = [roles.index(mq[c]) for c in sorted(mq)]
    ncz = sum(1 for op, qs, _ in ins if op.name == "cz")
    ncz_prep = ncz - sum(1 for c in core if c[0] == "cz")
    return dict(ins=ins, roles=roles, core=core, cz=ncz, cz_prep=ncz_prep, mpos=mpos)


def remap(tmp_ins, tmpl_roles, tile_roles, clbase):
    m = dict(zip(tmpl_roles, tile_roles))
    return [(op, [m[q] for q in qs], [clbase + c for c in cl]) for op, qs, cl in tmp_ins]


def meas_layout(tile, mpos):
    """Physical qubits measured into local clbits 0..n-1 of a tile: mpos[c] = position (in the template role order)
    of the qubit the template ISA measures into clbit c (routing may permute the copy-1 register and the ancilla)."""
    return [tile[i] for i in mpos]


def clbase(design, kind, idx):
    return 5 * idx if kind == "9" else 5 * design["n9"] + 4 * idx


def build_wide(t, ci, design, K, T9, T4, tmpl_roles9, tmpl_roles4, mpos9, mpos4, name):
    from qiskit import QuantumCircuit
    ncl = 5 * design["n9"] + 4 * design["n4"]
    qc = QuantumCircuit(t.num_qubits, ncl, name=name)
    if ci["kind"] == "kal":
        for kind, tiles, pats, mp in (("9", K["kafelki9"], ci["t9"], mpos9), ("4", K["kafelki4"], ci["t4"], mpos4)):
            for i, (tile, pat) in enumerate(zip(tiles, pats)):
                L = meas_layout(tile, mp)
                for k, bit in enumerate(pat):
                    if bit == "1":
                        qc.x(L[k])
        for kind, tiles, mp in (("9", K["kafelki9"], mpos9), ("4", K["kafelki4"], mpos4)):
            for i, tile in enumerate(tiles):
                for k, q in enumerate(meas_layout(tile, mp)):
                    qc.measure(q, clbase(design, kind, i) + k)
        return qc
    for i, (tile, key) in enumerate(zip(K["kafelki9"], ci["t9"])):
        for op, qs, cl in remap(T9[key]["ins"], tmpl_roles9, tile, clbase(design, "9", i)):
            qc.append(op, qs, cl)
    for i, (tile, key) in enumerate(zip(K["kafelki4"], ci["t4"])):
        for op, qs, cl in remap(T4[key]["ins"], tmpl_roles4, tile, clbase(design, "4", i)):
            qc.append(op, qs, cl)
    return qc


def build(a):
    from qiskit import qpy, transpile
    import tiles9 as KF
    import probes
    CB = import_feas()
    DD = import_dd()
    svc = service() if (a.odswiez_target or not a.offline) else None
    if a.odswiez_target:
        import pickle
        b = svc.backend(BACKEND)
        pickle.dump(b.target, open(DANE / "target_ibm_aachen.pkl", "wb"))
        atomic_json(DANE / "target_ibm_aachen.meta.json", dict(taken_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                    backend=BACKEND, read_instance=INSTANCE, last_update_date=str(b.properties().last_update_date)))
    t, tp = load_target()
    K = json.load(open(DANE / "tiles.json"))
    tmpl = json.load(open(DANE / "template.json"))
    S = probes.load()
    V = members()
    bad, rows = check_tiles(t, K)
    if bad:
        raise SystemExit(f"ERROR: tiles {bad} do not satisfy filters at shutter -> regenerate tiles9.py")
    n9, n4 = K["n9"], K["n4"]
    n_circ = PR.build_design(n9, n4, 1)["n_circuits"]
    shots = PR.shots_for_budget(n_circ, PARAMS["budzet_kons_s"])
    design = PR.build_design(n9, n4, shots)
    adj = KF.graph(t)
    types2, types1 = PR.slot_types()
    T9 = {k: template_isa(k, S, V, tmpl, K, adj, t) for k in types2}
    T4 = {k: template_isa(k, S, V, tmpl, K, adj, t) for k in types1}
    cores = collections.defaultdict(set)
    for k, v in T9.items():
        cores[PR.parse(k)["probe"] + ("|f" if PR.parse(k)["flip"] else "|n")].add(tuple(v["core"]))
    core_info = {P: len(c) for P, c in cores.items()}
    cz9 = {k: (v["cz"], v["cz_prep"]) for k, v in T9.items()}
    cz4 = {k: (v["cz"], v["cz_prep"]) for k, v in T4.items()}
    log(f"ISA templates: 2 copies {len(T9)} types, CZ {min(c for c, _ in cz9.values())}-{max(c for c, _ in cz9.values())} "
        f"(preparation {sorted({p for _, p in cz9.values()})}); core identical in probe types: "
        f"{ {P: n == 1 for P, n in core_info.items()} }; 1 copy {len(T4)} types, CZ {sorted({c for c, _ in cz4.values()})}")
    tr9, tr4 = T9[types2[0]]["roles"], T4[types1[0]]["roles"]
    mpos9, mpos4 = T9[types2[0]]["mpos"], T4[types1[0]]["mpos"]
    if any(v["mpos"] != mpos9 for v in T9.values()) or any(v["mpos"] != mpos4 for v in T4.values()):
        raise SystemExit("ERROR: different measurement maps between slot types (routing)")
    if sorted(mpos9) != sorted(set(mpos9)) or len(mpos9) != 5 or len(mpos4) != 4:
        raise SystemExit("BLAD: mapa pomiarow")
    colours = DD.bipartite_colours(t)
    circs, dd_stats = [], []
    t0 = time.time()
    for c, ci in enumerate(design["circuits"]):
        nm = f"protF0_{c:03d}_" + (f"r{ci['r']:03d}" if ci["kind"] == "pomiar" else f"kal{ci['k']}")
        A = build_wide(t, ci, design, K, T9, T4, tr9, tr4, mpos9, mpos4, nm)
        if ci["kind"] == "pomiar":
            B = DD.add_dd(A, t, colours)
            B.name = nm
            st = DD.check_pair(A, B, t)
            ia, ib = DD.idle_coverage(A, B, t)
            dA, dB = DD.circuit_duration(A, t), DD.circuit_duration(B, t)
            if dA != dB:
                raise SystemExit(f"ERROR: {nm}: DD changes duration")
            dd_stats.append(dict(st, idle_dt=int(ia), idle_bez_dd_dt=int(ib), dur_us=float(dA * t.dt * 1e6)))
        else:
            B = A
        circs.append(B)
    log(f"  wide circuits + XY4 (check_pair OK) [{time.time() - t0:.0f} s]")
    edges = set(t["cz"].keys())
    tc = t.timing_constraints()
    for c in circs:
        for ins in c.data:
            nm = ins.operation.name
            qs = tuple(c.find_bit(q).index for q in ins.qubits)
            if nm not in NATIVE:
                raise SystemExit(f"BLAD: {c.name}: nienatywna {nm}")
            if nm == "delay":
                d = ins.operation.duration
                if ins.operation.unit != "dt" or d < tc.min_length or d % tc.granularity:
                    raise SystemExit(f"BLAD: {c.name}: zle opoznienie {d}")
                continue
            if nm == "cz" and qs not in edges:
                raise SystemExit(f"BLAD: {c.name}: cz{qs} poza grafem")
            if not t.instruction_supported(nm, qs):
                raise SystemExit(f"BLAD: {c.name}: {nm}{qs} nieobslugiwane")
    bk = CB.SnapBackend(t)
    for i in ((0, len(circs) // 2, len(circs) - 1) if a.szybko else range(len(circs))):
        tq = transpile(circs[i], backend=bk, optimization_level=0, initial_layout=list(range(t.num_qubits)))
        if list(tq.layout.final_index_layout()) != list(range(t.num_qubits)):
            raise SystemExit(f"BLAD: {circs[i].name}: final_index_layout po opt. 0 nietrywialny")
        if sum(tq.count_ops().values()) != sum(circs[i].count_ops().values()):
            raise SystemExit(f"ERROR: {circs[i].name}: opt. 0 changed the circuit")
    n2 = [sum(1 for x in c.data if x.operation.name == "cz") for c in circs]
    buf = io.BytesIO(); qpy.dump(circs, buf); raw = buf.getvalue()
    inputs = hashed_inputs()
    h = canon_hash(circs, shots, design, inputs)
    if canon_hash(qpy.load(io.BytesIO(raw)), shots, design, inputs) != h:
        raise SystemExit("ERROR: qpy does not reproduce circuits")
    if STAN.exists() and json.load(open(STAN)).get("plan_hash") != h:
        raise SystemExit("ERROR: state.json exists for a different plan - not overwritten")
    tot = shots * len(circs)
    budget = dict(obwody=len(circs), strzaly_na_obwod=shots, strzaly=tot, szac_kons_s=czas_kons(tot, len(circs)),
                  szac_fit_aachen_s=czas_fit(tot, len(circs)),
                  model=f"kons = 293 us * shots + 45 ms * circuits; fit Aachen = {US_FIT_AACHEN * 1e6:.1f} us * shots "
                        "+ 45 ms * circuits (db0cks6p9f3c73dakfeg: 208 x 3100 -> 171 s)",
                  wymagane_pozostale_s=czas_kons(tot, len(circs)) + MARGINES_S, budzet_kons_s=PARAMS["budzet_kons_s"])
    if svc is not None:
        u = usage(svc)
        budget["usage_dry_run"] = u
        log(f"service.usage() [{INSTANCE}]: used {u['consumed']:.0f} s, limit {u['limit']} s, remaining {u['remaining']:.0f} s")
        if u["remaining"] < budget["wymagane_pozostale_s"]:
            log(f"NOTE: remaining {u['remaining']:.0f} s < required {budget['wymagane_pozostale_s']:.1f} s -- --submit REJECTED")
    tmeta = DANE / "target_ibm_aachen.meta.json"
    plan = dict(backend=BACKEND, instance=INSTANCE, plan_hash=h, qpy_sha256=hashlib.sha256(raw).hexdigest(),
                hashed_inputs=inputs, shots=shots, n_circuits=len(circs), n9=n9, n4=n4,
                tiles9=K["kafelki9"], tiles4=K["kafelki4"], mpos9=mpos9, mpos4=mpos4, design=design, budzet=budget,
                cz_szablony_2k={k: v for k, v in cz9.items()}, cz_szablony_1k={k: v for k, v in cz4.items()},
                rdzen_identyczny=core_info, cz_na_obwod=dict(min=min(n2), max=max(n2)),
                czas_obwodu_us=dict(min=min(d["dur_us"] for d in dd_stats), max=max(d["dur_us"] for d in dd_stats)),
                dd=dict(opis=PARAMS["dd"], bloki_XY4=sum(d["n_dd_blocks"] for d in dd_stats),
                        bezczynnosc_pokryta=1 - sum(d["idle_bez_dd_dt"] for d in dd_stats) / max(1, sum(d["idle_dt"] for d in dd_stats))),
                aktywne_kubity=len({q for tl in K["kafelki9"] + K["kafelki4"] for q in tl}),
                target_meta=json.load(open(tmeta)) if tmeta.exists() else dict(plik=str(tp)),
                target_sha256=sha256_file(tp), kafelki_kontrola=rows, names=[c.name for c in circs],
                built_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    try:
        from common import PROTF
        pi = json.load(open(PROTF / "plan" / "plan.json"))
        ci2 = [v[0] for v in pi["cz_szablony_2k"].values()]; ci1 = [v[0] for v in pi["cz_szablony_1k"].values()]
        plan["porownanie_ico"] = dict(plan_hash_ico=pi["plan_hash"], cz_2k_ico=[min(ci2), max(ci2)],
                                      cz_2k_zero=[min(c for c, _ in cz9.values()), max(c for c, _ in cz9.values())],
                                      cz_1k_ico=sorted(set(ci1)), cz_1k_zero=sorted({c for c, _ in cz4.values()}),
                                      cz_na_obwod_ico=pi["cz_na_obwod"], czas_obwodu_us_ico=pi["czas_obwodu_us"],
                                      tiles_identyczne=(pi["tiles9"] == plan["tiles9"] and pi["tiles4"] == plan["tiles4"]))
        log(f"comparison with rho_ico: CZ 2 copies {plan['porownanie_ico']['cz_2k_zero']} (ico {plan['porownanie_ico']['cz_2k_ico']}), "
            f"1 copy {plan['porownanie_ico']['cz_1k_zero']} (ico {plan['porownanie_ico']['cz_1k_ico']}), CZ/circuit "
            f"{plan['cz_na_obwod']} (ico {pi['cz_na_obwod']}), the same tiles: {plan['porownanie_ico']['tiles_identyczne']}")
    except FileNotFoundError:
        pass
    (PLAN / "plan.qpy").write_bytes(raw)
    atomic_json(PLAN / "plan.json", plan)
    write_public_hash(plan)
    atomic_json(PLAN / "plan_record.json", dict(plan_hash=h, params=PARAMS, hashed_inputs=inputs,
                ustalone_utc=plan["built_utc"], dane_przed_ustaleniem="none (nothing sent)"))
    log(f"PLAN: {len(circs)} circuits x {shots} shots = {tot}; conservative estimate {budget['szac_kons_s']:.1f} s, fit Aachen "
        f"{budget['szac_fit_aachen_s']:.1f} s; CZ/circuit {min(n2)}-{max(n2)}; circuit time {plan['czas_obwodu_us']['min']:.2f}-"
        f"{plan['czas_obwodu_us']['max']:.2f} us; XY4 {plan['dd']['bloki_XY4']} blocks, idle coverage "
        f"{plan['dd']['bezczynnosc_pokryta']:.3f}; hash {h[:16]}")
    return plan


PUBLIC = HERE / "PUBLIC_HASH.txt"


def public_text(plan):
    return (f"art-Hidden-entanglement / zero-control_F_20261004 (null control, product-vector-gap protocol, ibm_aachen)\n"
            f"plan_sha256: {plan['plan_hash']}\n"
            f"covers: analysis plan (README section 1), parametry.PARAMS, analysis.py, target + probe, tiles, "
            f"circuits, shots ({plan['n_circuits']} x {plan['shots']})\n"
            f"fixed_utc: {plan['built_utc']}\n")


def write_public_hash(plan):
    PUBLIC.write_text(public_text(plan))
    log(f"PUBLICZNY_HASH.txt: {plan['plan_hash']}")


# ----------------------------------------------------------------------------------------------- ideal simulation
def tile_marginal_exact(wide, qubits_meas, all_qubits, clbits):
    """Exact distribution of the measured clbits (order of `clbits`) from the instructions on `all_qubits` only;
    raises if any instruction crosses the tile boundary or the measurement map differs."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    m = {q: i for i, q in enumerate(all_qubits)}
    sub = QuantumCircuit(len(all_qubits))
    meas = {}
    for it in wide.data:
        qs = [wide.find_bit(q).index for q in it.qubits]
        inside = [q in m for q in qs]
        if any(inside) and not all(inside):
            raise AssertionError(f"instruction {it.operation.name}{qs} intersects tile")
        if not any(inside) or it.operation.name in ("barrier", "delay"):
            continue
        if it.operation.name == "measure":
            meas[wide.find_bit(it.clbits[0]).index] = qs[0]
            continue
        sub.append(it.operation, [m[q] for q in qs])
    want = {c: q for c, q in zip(clbits, qubits_meas)}
    if meas != want:
        raise AssertionError(f"mapa pomiarow {meas} != {want}")
    p = Statevector(sub).probabilities()
    idx = np.arange(len(p)); key = np.zeros_like(idx)
    for j, q in enumerate(qubits_meas):
        key |= ((idx >> m[q]) & 1) << j
    out = np.zeros(2 ** len(qubits_meas)); np.add.at(out, key, p)
    return out


def single_tile_probs(key, T, roles, mpos):
    """Exact clbit distribution of the single-tile ISA circuit (template, no DD) of a slot type."""
    from qiskit import QuantumCircuit
    nq = max(roles) + 1
    nb = len(mpos)
    qc = QuantumCircuit(nq, nb)
    for op, qs, cl in T["ins"]:
        qc.append(op, qs, cl)
    return tile_marginal_exact(qc, meas_layout(roles, mpos), list(roles), list(range(nb)))


def simulate(a):
    """(1) wide-circuit tile marginal == single-tile ISA circuit of its slot type (multiplexing + DD), tol 1e-9;
    (2) single-tile ISA circuit == logical circuit (transpilation), tol 1e-7 (2q-synthesis round-off), recorded."""
    import probes, tiles9 as KF
    plan, circs = load_plan()
    S = probes.load()
    V = members()
    t, _ = load_target()
    K = json.load(open(DANE / "tiles.json")); tmpl = json.load(open(DANE / "template.json"))
    adj = KF.graph(t)
    design = plan["design"]
    sp = PLAN / "sim_status.json"
    st = json.load(open(sp)) if sp.exists() else {}
    if st.get("plan_hash") != plan["plan_hash"]:
        st = dict(plan_hash=plan["plan_hash"], done={}, status="w toku")
    types2, types1 = PR.slot_types()
    single, logic_diff = {}, {}
    for key in types2 + types1:
        T = template_isa(key, S, V, tmpl, K, adj, t)
        mp = plan["mpos9"] if PR.parse(key)["k"] == 2 else plan["mpos4"]
        single[key] = single_tile_probs(key, T, T["roles"], mp)
        logic_diff[key] = float(np.abs(single[key] - OB.probs_logical(logical_circuit(key, S, V))).max())
    lmax = max(logic_diff.values())
    log(f"  single-tile ISA vs logical circuit: max |dp| = {lmax:.1e} (tolerance 1e-7)")
    if lmax > 1e-7:
        raise SystemExit(f"ERROR: transpilation changes layout by {lmax:.1e}")
    st["isa_vs_logiczny_max"] = lmax
    t0 = last = time.time()
    for c, (qc, ci) in enumerate(zip(circs, design["circuits"])):
        if str(c) in st["done"]:
            continue
        dmax = 0.0
        for kind, tiles, keys, mp, nb in (("9", plan["tiles9"], ci["t9"], plan["mpos9"], 5),
                                          ("4", plan["tiles4"], ci["t4"], plan["mpos4"], 4)):
            for i, (tile, key) in enumerate(zip(tiles, keys)):
                L = meas_layout(tile, mp)
                cl = [clbase(design, kind, i) + k for k in range(nb)]
                pr = tile_marginal_exact(qc, L, list(tile), cl)
                if ci["kind"] == "kal":
                    want = np.zeros(2 ** nb); want[sum(int(b) << k for k, b in enumerate(key))] = 1
                else:
                    want = single[key]
                dmax = max(dmax, float(np.abs(pr - want).max()))
        st["done"][str(c)] = dmax
        if dmax > 1e-9:
            st["status"] = "BLAD"; atomic_json(sp, st)
            raise SystemExit(f"ERROR: {qc.name}: max |p_tile - p_single_tile| = {dmax:.2e} > 1e-9")
        if time.time() - last > 20:
            atomic_json(sp, st); last = time.time()
            log(f"  ideal simulation: {len(st['done'])}/{len(circs)}")
    m = max(st["done"].values())
    st.update(status="ok", n=len(st["done"]), max_diff=m, n_kafelkow_obwodow=len(circs) * (plan["n9"] + plan["n4"]),
              finished_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    atomic_json(sp, st)
    log(f"ideal simulation: {len(circs)} circuits x {plan['n9'] + plan['n4']} tiles, max |p_tile - p_single_tile| = "
        f"{m:.1e}; ISA vs logical {lmax:.1e} -> OK [{time.time() - t0:.0f} s]")


# ----------------------------------------------------------------------------------------------- submit
def git_guard():
    """Clean git status of this directory and tracked plan files; returns HEAD commit hash. Writes nothing."""
    rel = HERE.relative_to(REPO)
    r = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", str(rel)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"ERROR: git status not working: {r.stderr.strip()}")
    if r.stdout.strip():
        raise SystemExit("ERROR: experiment directory has uncommitted changes (git status --porcelain non-empty):\n"
                         f"{r.stdout}\nCommit the changes first.")
    for f in ("README.md", "parameters.py", "analysis.py", "plan.py", "target_null.py", "probes.py", "PUBLIC_HASH.txt",
              "plan/plan.json", "plan/plan.qpy", "plan/plan_record.json", "plan/sim_status.json", "data/probes.json",
              "data/template.json", "data/tiles.json", "data/ensemble_null.npz"):
        q = subprocess.run(["git", "-C", str(REPO), "ls-files", "--error-unmatch", str(rel / f)], capture_output=True, text=True)
        if q.returncode:
            raise SystemExit(f"ERROR: {rel / f} is not tracked in git")
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if len(head) != 40:
        raise SystemExit("ERROR: missing HEAD commit")
    return head


def submit(a):
    if not (a.symulacja_ok and a.zgoda_KB):
        raise SystemExit("ERROR: required --symulacja-ok and --zgoda-KB (explicit consent to submit)")
    if not (a.hash_publiczny or a.bez_publicznego_hasha):
        raise SystemExit("ERROR: give --hash-publiczny <URL of the public record of the plan hash> or, deliberately, --bez-publicznego-hasha")
    head = git_guard()                         # first, before anything writes into the directory
    from qiskit_ibm_runtime import SamplerV2
    plan, circs = load_plan()
    if not PUBLIC.exists() or PUBLIC.read_text() != public_text(plan):
        raise SystemExit("ERROR: PUBLIC_HASH.txt does not contain hash of this plan")
    sp = PLAN / "sim_status.json"
    if not sp.exists() or json.load(open(sp)).get("plan_hash") != plan["plan_hash"] or json.load(open(sp))["status"] != "ok":
        raise SystemExit("ERROR: no completed ideal simulation for this plan (--simulate)")
    pr = json.load(open(PLAN / "plan_record.json"))
    if pr["plan_hash"] != plan["plan_hash"]:
        raise SystemExit("ERROR: plan_record refers to a different plan")
    svc = service()
    backend = svc.backend(plan["backend"])
    stan = json.load(open(STAN)) if STAN.exists() else dict(plan_hash=plan["plan_hash"], backend=plan["backend"],
                                                             instance=INSTANCE, jobs=[])
    if stan["plan_hash"] != plan["plan_hash"]:
        raise SystemExit("ERROR: state.json refers to a different plan")
    if stan["jobs"]:
        raise SystemExit(f"ERROR: already sent: {[j['job_id'] for j in stan['jobs']]} -- use --receive")
    tag = "protF0-" + plan["plan_hash"][:10]
    try:
        old = list(svc.jobs(backend_name=plan["backend"], job_tags=[tag], limit=20))
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"ERROR: cannot check tasks after tag ({e}); not sending")
    if old:
        raise SystemExit(f"ERROR: there are jobs with tag {tag}: {[j.job_id() for j in old]}; add manually to state.json")
    t = backend.target
    K = dict(kafelki9=plan["tiles9"], kafelki4=plan["tiles4"])
    bad, _ = check_tiles(t, K)
    if bad:
        raise SystemExit(f"ERROR: tiles {bad} do not meet filters for current calibration; new plan")
    for c in circs:
        for ins in c.data:
            qs = tuple(c.find_bit(q).index for q in ins.qubits)
            if ins.operation.name not in ("delay", "barrier") and not t.instruction_supported(ins.operation.name, qs):
                raise SystemExit(f"ERROR: {c.name}: {ins.operation.name}{qs} is no longer in target")
    u = usage(svc)
    est = plan["budzet"]["szac_kons_s"]
    need = est + MARGINES_S
    log(f"usage [{INSTANCE}]: used {u['consumed']:.0f} s, limit {u['limit']} s, remaining {u['remaining']:.0f} s; "
        f"conservative estimate {est:.1f} s, required >= {need:.1f} s; commit {head[:12]}")
    if u["remaining"] < need:
        raise SystemExit(f"ERROR: remaining {u['remaining']:.0f} s < {need:.1f} s. Nothing sent.")
    sampler = SamplerV2(mode=backend)
    o = sampler.options
    o.default_shots = plan["shots"]
    o.dynamical_decoupling.enable = False      # XY4 is explicit in the circuits
    o.twirling.enable_gates = False
    o.twirling.enable_measure = False
    o.max_execution_time = int(min(u["remaining"] - 5, math.ceil(1.15 * est)))
    o.environment.job_tags = [tag, "commit-" + head[:12], "kontrolaZerowaF", "rho0_separowalny", "ref-db12j6p4b8",
                              plan["backend"]]
    log(f"wysylam: {len(circs)} PUB x {plan['shots']} strz., max_execution_time {o.max_execution_time} s, tagi {o.environment.job_tags}")
    job = sampler.run([(c,) for c in circs])
    stan["jobs"].append(dict(job_id=job.job_id(), submitted_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                             shots=plan["shots"], n_pub=len(circs), est_kons_s=est, remaining_before_s=u["remaining"],
                             max_execution_time=o.max_execution_time, tags=list(o.environment.job_tags), git_commit=head,
                             hash_publiczny=a.hash_publiczny or "NONE (--bez-publicznego-hasha)"))
    atomic_json(STAN, stan)
    log(f"JOB ID: {job.job_id()} (state.json saved)")


def odbierz(a):
    from qiskit_ibm_runtime import QiskitRuntimeService
    if not STAN.exists():
        raise SystemExit("ERROR: state.json missing")
    stan = json.load(open(STAN))
    plan, circs = load_plan()
    if stan["plan_hash"] != plan["plan_hash"]:
        raise SystemExit("ERROR: state for a different plan")
    svc = QiskitRuntimeService(name=stan["instance"])
    n9, n4 = plan["n9"], plan["n4"]
    t_end = time.time() + a.czekaj
    while True:
        pending = 0
        for jb in stan["jobs"]:
            out = WYNIKI / f"{jb['job_id']}.npz"
            if out.exists():
                continue
            job = svc.job(jb["job_id"])
            s = str(job.status())
            log(f"  {jb['job_id']}: {s}")
            if s.endswith("DONE"):
                res = job.result()
                if len(res) != len(circs):
                    raise SystemExit(f"ERROR: {len(res)} results, expected {len(circs)}")
                K9 = np.zeros((len(circs), n9, 32), np.int64); K4 = np.zeros((len(circs), n4, 16), np.int64)
                raw = {}
                for c, pub in enumerate(res):
                    ba = pub.data.c
                    if ba.num_shots != plan["shots"] or ba.num_bits != 5 * n9 + 4 * n4:
                        raise SystemExit(f"ERROR: circuit {c}: {ba.num_shots} shots, {ba.num_bits} bits")
                    raw[f"c{c:03d}"] = ba.array
                    for i in range(n9):
                        for x, n in ba.slice_bits(list(range(5 * i, 5 * i + 5))).get_int_counts().items():
                            K9[c, i, x] = n
                    for u in range(n4):
                        b0 = 5 * n9 + 4 * u
                        for x, n in ba.slice_bits(list(range(b0, b0 + 4))).get_int_counts().items():
                            K4[c, u, x] = n
                np.savez(WYNIKI / f"{jb['job_id']}_bits.npz", **raw)
                np.savez(out, K9=K9, K4=K4, plan_hash=np.array(plan["plan_hash"]))
                meta = dict(job_id=jb["job_id"], plan_hash=plan["plan_hash"], created=str(getattr(job, "creation_date", None)))
                try:
                    meta["metrics"] = job.metrics()
                    meta["usage_seconds"] = (meta["metrics"].get("usage") or {}).get("quantum_seconds")
                except Exception as e:  # noqa: BLE001
                    meta["metrics_error"] = str(e)
                atomic_json(WYNIKI / f"{jb['job_id']}.json", meta)
                log(f"  saved results/{jb['job_id']}.npz (QPU {meta.get('usage_seconds')} s); analysis: "
                    f"analysis.py --results results/{jb['job_id']}.npz")
            elif s.endswith("ERROR") or s.endswith("CANCELLED"):
                raise SystemExit(f"ERROR: job {jb['job_id']} {s}")
            else:
                pending += 1
        if pending == 0 or time.time() > t_end:
            log(f"oczekujacych: {pending}")
            return pending
        time.sleep(min(30, max(1, t_end - time.time())))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--simulate", action="store_true")
    g.add_argument("--submit", action="store_true")
    g.add_argument("--odbierz", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--odswiez-target", action="store_true")
    ap.add_argument("--szybko", action="store_true")
    ap.add_argument("--symulacja-ok", action="store_true")
    ap.add_argument("--zgoda-KB", dest="zgoda_KB", action="store_true")
    ap.add_argument("--czekaj", type=float, default=0)
    ap.add_argument("--hash-publiczny", dest="hash_publiczny", default=None)
    ap.add_argument("--bez-publicznego-hasha", dest="bez_publicznego_hasha", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        build(a)
    elif a.simulate:
        simulate(a)
    elif a.submit:
        submit(a)
    else:
        sys.exit(1 if odbierz(a) else 0)


if __name__ == "__main__":
    main()
