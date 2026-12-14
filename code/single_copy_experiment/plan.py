"""Plan ISA experiment BE (icosahedron state 3x3 + I/9) on ibm_aachen with multiplexing N tiles; single job.

  --dry-run   [--refresh-target] [--offline]: snapshot target (readout, account ibm-account), tile check against current calibration, ISA circuit construction (design.py), checks (native gates, calibrations, measurement map, final_index_layout of each preparation and wide circuit after opt. 0), budget, service.usage(). -> plan/plan.json, plan/plan.qpy, data/plan_record.json (p, N, decision rule, plan hash)
  --simulate  exact ideal simulation: boundary decomposition of EACH tile in EACH wide circuit = intended single-tile circuit (ideal vector + measurement rotation) to 1e-9 -> plan/sim_status.json (resumable)
  --submit --symulacja-ok --zgoda-KB: submission (SamplerV2, single job); state.json immediately after run()
  --receive [--wait S]: download results -> results/<job_id>.npz (K[c,t,x], raw bits) + .json (metrics, usage)
Nothing is sent without --submit --symulacja-ok --zgoda-KB."""
import argparse, datetime as dt, hashlib, io, json, math, pickle, sys, time
import numpy as np
from common import (HERE, DANE, PLAN, WYNIKI, LOGI, atomic_json, log_to, sha256_file, czas_fit, czas_kons,
                     MARGINES_S, US_KONS, OVH_FIT, US_FIT)
import design as P
import circuits as O

INSTANCE = "ibm-account"
BACKEND = "ibm_aachen"
KONS_MAX_S = 200.0                    # conservative estimate (293 µs/shot + 45 ms/circuit) <= 200 s (limit 270 s from 03.10)
STAN = HERE / "state.json"
log = log_to(LOGI / "plan.log")


# ----------------------------------------------------------------------------------------------- service (read)
def service():
    from qiskit_ibm_runtime import QiskitRuntimeService
    try:
        return QiskitRuntimeService(name=INSTANCE)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"BLAD: konto '{INSTANCE}' niedostepne ({type(e).__name__}: {e})")


def usage(svc):
    u = svc.usage()
    return dict(consumed=float(u.get("usage_consumed_seconds", float("nan"))), limit=u.get("usage_limit_seconds"),
                remaining=float(u.get("usage_remaining_seconds", 0.0)), raw={k: v for k, v in u.items() if k != "instance_id"})


def snapshot_target(svc):
    b = svc.backend(BACKEND)
    t = b.target
    props = b.properties()
    p = DANE / "target_ibm_aachen.pkl"
    pickle.dump(t, open(p, "wb"))
    meta = dict(taken_utc=dt.datetime.now(dt.timezone.utc).isoformat(), backend=BACKEND, read_instance=INSTANCE,
                last_update_date=str(props.last_update_date))
    atomic_json(DANE / "target_ibm_aachen.meta.json", meta)
    log(f"new snapshot target {BACKEND} (calibration {props.last_update_date})")
    return t


def load_target():
    from common import load_target_snapshot
    return load_target_snapshot()


class Snap:
    def __init__(self, t):
        from target_backend import SnapBackend
        self.bk = SnapBackend(t)


# ----------------------------------------------------------------------------------------------- tile control
def check_tiles(t, tiles):
    import tiles as KF
    bad, rows = [], []
    for tile in tiles:
        ok = all(KF.qubit_ok(t, q) for q in tile)
        cz = [KF.cz_err(t, tile[i], tile[i + 1]) for i in range(3)]
        ok = ok and max(cz) < KF.CZ_MAX
        c = KF.path_cost(t, tuple(tile))
        rows.append(dict(tile=tile, ok=ok, eps_prep=c["eps_prep"], ro=c["ro"], cz=cz))
        if not ok:
            bad.append(tile)
    return bad, rows


# ----------------------------------------------------------------------------------------------- hash
def canon_hash(circs, shots, design):
    h = hashlib.sha256()
    for c in circs:
        h.update(c.name.encode())
        for ins in c.data:
            op = ins.operation
            h.update(repr((op.name, [c.find_bit(q).index for q in ins.qubits], [c.find_bit(x).index for x in ins.clbits],
                           [round(float(p), 12) for p in op.params])).encode())
    h.update(json.dumps(shots).encode())
    h.update(json.dumps(design, sort_keys=True).encode())
    return h.hexdigest()


def load_plan():
    from qiskit import qpy
    pj = PLAN / "plan.json"
    if not pj.exists():
        raise SystemExit("ERROR: no plan (first --dry-run)")
    plan = json.load(open(pj))
    raw = (PLAN / "plan.qpy").read_bytes()
    if hashlib.sha256(raw).hexdigest() != plan["qpy_sha256"]:
        raise SystemExit("BLAD: plan.qpy zmieniony (sha256)")
    circs = qpy.load(io.BytesIO(raw))
    if canon_hash(circs, plan["shots"], plan["design"]) != plan["plan_hash"]:
        raise SystemExit("ERROR: plan.qpy hash does not match canonical hash")
    return plan, circs


# ----------------------------------------------------------------------------------------------- budowa
def build(a):
    from qiskit import qpy, transpile
    svc = None
    if a.odswiez_target or not a.offline:
        svc = service()
    if a.odswiez_target:
        t = snapshot_target(svc); tp = DANE / "target_ibm_aachen.pkl"
    else:
        t, tp = load_target()
    wyb = json.load(open(DANE / "choice_p.json"))
    N, p = wyb["N"], wyb["p"]
    K = json.load(open(DANE / "tiles.json"))
    tiles = K["wybory"][str(N)]["kafelki"]
    bad, rows = check_tiles(t, tiles)
    for r in rows:
        log(f"  tile {r['tile']}: eps_prep {r['eps_prep']:.4f} CZ {np.round(r['cz'], 4).tolist()} readout "
            f"{np.round(r['ro'], 4).tolist()} {'OK' if r['ok'] else 'BAD'}")
    if bad:
        raise SystemExit(f"ERROR: tiles {bad} do not satisfy filters during current calibration -> tiles.py, "
                         "tile_states.py, simulation.py --choose again")
    n_circ = len(P.build_design(tiles, 1)["circuits"])
    shots = P.shots_for_budget(n_circ, KONS_MAX_S)
    design = P.build_design(tiles, shots)
    log(f"project: N = {N} tiles, B = {design['B']} blocks x L = {design['L']} settings + {P.N_KAL} calibrations = "
        f"{design['n_circuits']} circuits x {shots} shots; p = {p}")
    V = np.load(DANE / "ensemble4.npz")["V"]
    bk = Snap(t).bk
    cache = {}
    t0 = time.time()
    for ti, tile in enumerate(tiles):
        for st in range(O.N_STATES):
            cache[(st, ti)] = O.prep_isa(st, tile, bk, V)          # final_index_layout checked inside
    log(f"  ISA preparations: {len(cache)} (state x tiles), CZ members "
        f"{sorted({O.n2q(cache[(j, ti)][0]) for j in range(4) for ti in range(N)})} [{time.time() - t0:.0f} s]")
    circs = []
    for c, ci in enumerate(design["circuits"]):
        nm = f"be_mux_{c:03d}_" + (f"b{ci['b']}r{ci['r']:03d}" if ci["kind"] == "tomo" else f"kal{ci['k']}")
        circs.append(O.build_wide(t.num_qubits, tiles, [tuple(x) for x in ci["tiles"]], cache, nm))
    # checks: native, consistency, measurement map, opt. 0 run with trivial basis does not change anything
    edges = set(t["cz"].keys())
    act_all = sorted({q for tl in tiles for q in tl})
    for c in circs:
        for ins in c.data:
            nm = ins.operation.name
            qs = tuple(c.find_bit(q).index for q in ins.qubits)
            if nm not in O.NATIVE:
                raise SystemExit(f"ERROR: {c.name}: non-native instruction {nm}")
            if nm == "cz" and qs not in edges:
                raise SystemExit(f"BLAD: {c.name}: cz{qs} poza grafem")
            if not t.instruction_supported(nm, qs):
                raise SystemExit(f"ERROR: {c.name}: {nm}{qs} not handled by target")
    for i in (0, len(circs) // 2, len(circs) - 1) if a.szybko else range(len(circs)):
        tq = transpile(circs[i], backend=bk, optimization_level=0, initial_layout=list(range(t.num_qubits)))
        fil = list(tq.layout.final_index_layout())
        if fil != list(range(t.num_qubits)):
            raise SystemExit(f"ERROR: {circs[i].name}: final_index_layout after opt. 0 is not trivial")
        if tq.count_ops().get("swap", 0) or sum(tq.count_ops().values()) != sum(circs[i].count_ops().values()):
            raise SystemExit(f"ERROR: {circs[i].name}: opt. 0 changed the circuit")
    log(f"  ISA checks OK ({len(circs)} circuits; opt. 0 with trivial basis unchanged; active qubits {len(act_all)})")
    depth = [c.depth() for c in circs]
    n2 = [sum(1 for x in c.data if x.operation.name == "cz") for c in circs]
    dur = []
    for i in range(len(circs)):
        try:
            dur.append(float(circs[i].estimate_duration(t, unit="s")) * 1e6)
        except Exception as e:  # noqa: BLE001
            log(f"  (estimate_duration niedostepne: {e})"); break
    buf = io.BytesIO(); qpy.dump(circs, buf); raw = buf.getvalue()
    h = canon_hash(circs, shots, design)
    if canon_hash(qpy.load(io.BytesIO(raw)), shots, design) != h:
        raise SystemExit("ERROR: qpy does not reproduce circuits (canonical hash)")
    if STAN.exists() and json.load(open(STAN)).get("plan_hash") != h:
        raise SystemExit("ERROR: state.json exists for a different plan - not overwritten")
    tot = shots * len(circs)
    budget = dict(obwody=len(circs), strzaly_na_obwod=shots, strzaly=tot,
                  szac_kons_s=czas_kons(tot, len(circs)), szac_fit_s=czas_fit(tot, len(circs)),
                  szac_293_bez_narzutu_s=US_KONS * tot,
                  model="kons = 293 us * shots + 45 ms * circuits; fit = 264 us * shots + 45 ms * circuits (companion paper, 3 tasks)",
                  wymagane_pozostale_s=czas_kons(tot, len(circs)) + MARGINES_S,
                  max_execution_time_s=None)
    u = None
    if svc is not None:
        u = usage(svc)
        budget.update(usage_dry_run=u, max_execution_time_s=int(min(u["remaining"] - 5, math.ceil(1.15 * budget["szac_kons_s"]))))
        log(f"service.usage() [{INSTANCE}]: used {u['consumed']:.0f} s, limit {u['limit']} s, remaining {u['remaining']:.0f} s")
        if u["remaining"] < budget["wymagane_pozostale_s"]:
            log(f"NOTE: {u['remaining']:.0f} s remaining < required {budget['wymagane_pozostale_s']:.1f} s -- --submit will refuse")
    tmeta = DANE / "target_ibm_aachen.meta.json"
    plan = dict(backend=BACKEND, instance=INSTANCE, plan_hash=h, qpy_sha256=hashlib.sha256(raw).hexdigest(), shots=shots,
                n_circuits=len(circs), N=N, p=p, tiles=tiles, design=design, budzet=budget,
                glebokosc=dict(min=min(depth), max=max(depth)), czas_obwodu_us=dict(min=min(dur), max=max(dur)) if dur else None, cz_na_obwod=dict(min=min(n2), max=max(n2)),
                szerokosc=t.num_qubits, aktywne_kubity=len(act_all), parametry_wiazania=0,
                target_meta=json.load(open(tmeta)) if tmeta.exists() else dict(plik=str(tp)),
                target_sha256=sha256_file(tp), kafelki_kontrola=rows,
                names=[c.name for c in circs], built_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    (PLAN / "plan.qpy").write_bytes(raw)
    atomic_json(PLAN / "plan.json", plan)
    prer = dict(plan_hash=h, N=N, p=p, wybor=wyb["regula"], stan="icosahedron 3x3 (rho = Pi_range/4), ensemble 4 members with equal weights",
                definicja_rho_bar=P.__doc__.split("Certified state")[1].strip(),
                statystyki=dict(CCNR="W = Tr[M rho^]/Tr[Pi rho^], M from SVD realignment of the ideal state (W_sep <= 1)",
                                PPT="lambda_min((Pi rho^ Pi / Tr)^Gamma_A)"),
                estymator="linear (Pauli inversion, multiplicative readout mitigation per tile from the circuit of this task)",
                niepewnosc="bootstrap from shots B = 1000 (baseline); two-stage (tiles + shots) and MLE reported",
                regula_decyzji="BE demonstrated <=> (W - 1)/sd_boot(W) >= 5 AND lambda_min/sd_boot(lambda) >= 5 (one-sided)",
                zachowawczo=("strict certificate (strict.py, variant 'emp'): matrix Bernstein (Tropp) for (Pi rho^ Pi)^Gamma, block S = kernel of ideal rho^Gamma (5D) + remainder, variance from data (Weissman L1 + Clopper-Pearson), alpha = 2.87e-7 one-sided; CCNR: scalar Bernstein for Tr[M rho^]. Conservative statement: 'non-asymptotic BE certificate' <=> lam_lower_emp > 0 AND Tr[M rho] - tau_emp > 1. Always reported; budget planned to pass 4 noise scenarios (choice_strict.py)"),
                dodatkowo="MLE (rho >= 0), two-stage bootstrap, tile consistency (chi2, scyzoryk) -- checks, not a condition",
                ustalone_utc=dt.datetime.now(dt.timezone.utc).isoformat(), dane_przed_ustaleniem="none (nothing sent)")
    old = json.load(open(DANE / "plan_record.json")) if (DANE / "plan_record.json").exists() else None
    if old and old["plan_hash"] != h and STAN.exists():
        raise SystemExit("ERROR: plan_record for a different plan, and state.json exists")
    atomic_json(DANE / "plan_record.json", prer)
    log(f"PLAN: {len(circs)} circuits x {shots} shots = {tot} shots; conservative estimate {budget['szac_kons_s']:.1f} s, "
        f"fit {budget['szac_fit_s']:.1f} s; depth {min(depth)}-{max(depth)}, CZ/circuit {min(n2)}-{max(n2)}; "
        f"hash {h[:16]}")
    return plan


# ----------------------------------------------------------------------------------------------- ideal simulation
def simulate(a):
    plan, circs = load_plan()
    V = np.load(DANE / "ensemble4.npz")["V"]
    design = plan["design"]
    sp = PLAN / "sim_status.json"
    st = json.load(open(sp)) if sp.exists() else {}
    if st.get("plan_hash") != plan["plan_hash"]:
        st = dict(plan_hash=plan["plan_hash"], done={}, status="w toku")
    t0 = time.time(); last = t0
    for c, (qc, ci) in enumerate(zip(circs, design["circuits"])):
        if str(c) in st["done"]:
            continue
        dmax = 0.0
        for ti, (tile, sl) in enumerate(zip(plan["tiles"], ci["tiles"])):
            pr = O.tile_marginal_exact(qc, tile, ti)
            want = O.intended_probs(sl[1], sl[2], V) if sl[0] == "tomo" else O.intended_kal(sl[1])
            dmax = max(dmax, float(np.abs(pr - want).max()))
        st["done"][str(c)] = dmax
        if dmax > 1e-9:
            st["status"] = "BLAD"; atomic_json(sp, st)
            raise SystemExit(f"ERROR: {qc.name}: max |p_tile - p_target| = {dmax:.2e} > 1e-9")
        if time.time() - last > 20:
            atomic_json(sp, st); last = time.time()
            log(f"  simulation: {len(st['done'])}/{len(circs)}")
    m = max(st["done"].values())
    st.update(status="ok", n=len(st["done"]), max_diff=m, n_kafelkow_obwodow=len(circs) * plan["N"],
              finished_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    atomic_json(sp, st)
    log(f"ideal simulation: {len(circs)} circuits x {plan['N']} tiles, max |p - p_target| = {m:.1e} -> OK "
        f"[{time.time() - t0:.0f} s]")


# ----------------------------------------------------------------------------------------------- wysylka
def calibration_snapshot(backend, qubits):
    snap = {"taken_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    try:
        props = backend.properties()
        snap["last_update_date"] = str(props.last_update_date)
        snap["qubits"] = {q: {p.name: p.value for p in props.qubits[q]} for q in sorted(qubits)}
        snap["gates"] = [dict(gate=g.gate, qubits=g.qubits, params={p.name: p.value for p in g.parameters})
                         for g in props.gates if set(g.qubits) <= set(qubits)]
    except Exception as e:  # noqa: BLE001
        snap["properties_error"] = str(e)
    return snap


def submit(a):
    from qiskit_ibm_runtime import SamplerV2
    if not (a.symulacja_ok and a.zgoda_KB):
        raise SystemExit("ERROR: required --symulacja-ok and --zgoda-KB (explicit consent to submit)")
    plan, circs = load_plan()
    sp = PLAN / "sim_status.json"
    if not sp.exists() or json.load(open(sp)).get("plan_hash") != plan["plan_hash"] or json.load(open(sp))["status"] != "ok":
        raise SystemExit("ERROR: no completed ideal simulation for this plan (--simulate)")
    prer = json.load(open(DANE / "plan_record.json"))
    if prer["plan_hash"] != plan["plan_hash"]:
        raise SystemExit("ERROR: plan_record refers to a different plan")
    svc = service()
    try:
        backend = svc.backend(plan["backend"])
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"ERROR: account {INSTANCE} has no {plan['backend']} ({e})")
    stan = json.load(open(STAN)) if STAN.exists() else dict(plan_hash=plan["plan_hash"], backend=plan["backend"],
                                                             instance=INSTANCE, jobs=[])
    if stan["plan_hash"] != plan["plan_hash"]:
        raise SystemExit("ERROR: state.json refers to a different plan")
    if stan["jobs"]:
        log(f"already sent: {[j['job_id'] for j in stan['jobs']]} -- use --receive"); return
    tag = "be-mux-" + plan["plan_hash"][:10]
    try:
        old = list(svc.jobs(backend_name=plan["backend"], job_tags=[tag], limit=20))
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"ERROR: cannot check tasks after tag ({e}); not sending")
    if old:
        raise SystemExit(f"ERROR: tasks with tag {tag} outside state.json: {[j.job_id() for j in old]}; add manually")
    t = backend.target
    bad, rows = check_tiles(t, plan["tiles"])
    if bad:
        raise SystemExit(f"ERROR: tiles {bad} do not meet filters for current calibration; new plan")
    for c in circs:
        for ins in c.data:
            qs = tuple(c.find_bit(q).index for q in ins.qubits)
            if ins.operation.name == "cz" and not t.instruction_supported("cz", qs):
                raise SystemExit(f"ERROR: {c.name}: cz{qs} is no longer in target")
    u = usage(svc)
    est = plan["budzet"]["szac_kons_s"]
    need = est + MARGINES_S
    log(f"usage [{INSTANCE}]: used {u['consumed']:.0f} s, limit {u['limit']} s, remaining {u['remaining']:.0f} s; "
        f"conservative estimate {est:.1f} s, required >= {need:.1f} s")
    if u["remaining"] < need:
        raise SystemExit(f"ERROR: remaining {u['remaining']:.0f} s < {need:.1f} s. Nothing sent.")
    used = sorted({q for tl in plan["tiles"] for q in tl})
    snap = calibration_snapshot(backend, used)
    calf = WYNIKI / "calibration_before_submission.json"
    atomic_json(calf, snap)
    sampler = SamplerV2(mode=backend)
    o = sampler.options
    o.default_shots = plan["shots"]
    o.dynamical_decoupling.enable = False
    o.twirling.enable_gates = False
    o.twirling.enable_measure = False
    o.max_execution_time = int(min(u["remaining"] - 5, math.ceil(1.15 * est)))
    o.environment.job_tags = [tag, "BE", "ikosaedr", "multipleks", plan["backend"]]
    log(f"wysylam: {len(circs)} PUB x {plan['shots']} strz., max_execution_time {o.max_execution_time} s, tagi {o.environment.job_tags}")
    job = sampler.run([(c,) for c in circs])
    stan["jobs"].append(dict(job_id=job.job_id(), submitted_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                             shots=plan["shots"], n_pub=len(circs), est_kons_s=est, remaining_before_s=u["remaining"],
                             max_execution_time=o.max_execution_time, tags=list(o.environment.job_tags),
                             calibration_file=calf.name, calibration_date=snap.get("last_update_date")))
    atomic_json(STAN, stan)                    # immediately, before any waiting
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
    t_end = time.time() + a.czekaj
    N = plan["N"]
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
                K = np.zeros((len(circs), N, 16), np.int64)
                raw = {}
                for c, pub in enumerate(res):
                    ba = pub.data.c
                    if ba.num_shots != plan["shots"] or ba.num_bits != 4 * N:
                        raise SystemExit(f"ERROR: circuit {c}: {ba.num_shots} shots, {ba.num_bits} bits")
                    raw[f"c{c:03d}"] = ba.array
                    for ti in range(N):
                        for x, n in ba.slice_bits(list(range(4 * ti, 4 * ti + 4))).get_int_counts().items():
                            K[c, ti, x] = n
                np.savez(WYNIKI / f"{jb['job_id']}_bits.npz", **raw)
                np.savez(out, K=K, plan_hash=np.array(plan["plan_hash"]))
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
    ap.add_argument("--offline", action="store_true", help="dry-run without service.usage()")
    ap.add_argument("--odswiez-target", action="store_true")
    ap.add_argument("--szybko", action="store_true", help="dry-run: opt. 0 check only on 3 circuits")
    ap.add_argument("--symulacja-ok", action="store_true")
    ap.add_argument("--zgoda-KB", dest="zgoda_KB", action="store_true")
    ap.add_argument("--czekaj", type=float, default=0)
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
