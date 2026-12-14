"""NULL CONTROL copy of two_copy_experiment/simulation.py (+ scenarios deltam1/2). Noisy simulation of the plan (Aer noise model from the Aachen target snapshot), per (tile, slot type), exact probabilities (density matrix), and synthetic counts in the format of plan.py --receive (for analysis.py).

The tile circuit is cut out of the actual wide ISA circuit (with its staggered XY4), so the gates, the DD pulses and the idle windows are exactly those that would run. Tiles are simulated independently (crosstalk between tiles neglected, spacing >= 1 idle qubit).

Scenarios:
  aer     depolarising gate errors from the target + T1/T2 on gates and in idle windows (ALAP) + asymmetric read-out
          (e(0->1) = 0.6 e, e(1->0) = 1.4 e, e = target 'measure' error)
  aer2x   gate depolarising x 2, read-out x 1.5 (Aer was optimistic by 1.3-1.6x in infidelity on 03.10)
  koher   aer + static coherent errors: RZZ(theta_e) after every CZ, theta_e ~ N(0, 0.04 rad) fixed per edge,
          RX(eps_q) after every SX, eps_q ~ N(0, 0.01 rad) fixed per qubit (seed 4242). The calibration-transfer error
          then EMERGES from the structural differences between members and references (not injected).
  deltam1, deltam2   as delta1/2 with d = -1 %, -2 % (ensemble contrast LARGER than in the references: the sign that
          produces a spurious POSITIVE F; null control only)
  delta1, delta2   aer + injected calibration-model error: for the 2-copy ensemble slots (not the references) the
          ancilla contrast is reduced by delta = 1 %, 2 % (p'(0,r) = (1-d) p(0,r) + d (p(0,r)+p(1,r))/2), i.e. f_2 of
          the ensemble differs from f_2 of the references by -delta.
Outputs: sim/probs_<scen>.npz (checkpoint per tile: sim/ckpt_<scen>/<kind><i>.npz), sim/counts_<scen>_<rep>.npz.
Usage: simulation.py [--scen aer,aer2x,koher] [--repeat 1] [--processes 14]"""
import argparse, json, sys, time
import multiprocessing as mp
import numpy as np
from common import DANE, SYM, LOGI, atomic_npz, log_to, load_target, import_feas
import design as PR

log = log_to(LOGI / "simulation.log")
RO_ASYM = (0.6, 1.4)
BASE_SCEN = ("aer", "aer2x", "koher")
DERIVED = {"delta1": 0.01, "delta2": 0.02, "deltam1": -0.01, "deltam2": -0.02}   # m: ensemble contrast LARGER


def tile_subcircuit(wide, tile):
    from qiskit import QuantumCircuit
    S = set(tile)
    qc = QuantumCircuit(wide.num_qubits)
    for it in wide.data:
        qs = [wide.find_bit(q).index for q in it.qubits]
        if not set(qs) & S:
            continue
        if not set(qs) <= S:
            raise AssertionError("instruction cuts tile")
        if it.operation.name in ("measure", "barrier"):
            continue
        qc.append(it.operation, qs)
    return qc


def noisy_probs(qc, t, meas_q, scen, coh=None):
    """Density-matrix simulation of a tile circuit (no measurements) -> distribution over meas_q (clbit order),
    with read-out errors applied."""
    CB = import_feas()
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import thermal_relaxation_error, NoiseModel, depolarizing_error, ReadoutError
    from qiskit.circuit.library import RZZGate, RXGate
    s = CB.schedule_idle(qc, t)
    c, act = CB.compact(s)
    qp = t.qubit_properties
    gate_scale = 2.0 if scen == "aer2x" else 1.0
    nm = NoiseModel(basis_gates=["cz", "rz", "sx", "x", "delay", "id"])
    m = {q: i for i, q in enumerate(act)}
    for name in ("sx", "x"):
        for q in act:
            prop = t[name][(q,)]
            tr = thermal_relaxation_error(qp[q].t1, min(qp[q].t2, 2 * qp[q].t1), prop.duration)
            nm.add_quantum_error(depolarizing_error(min(2 * prop.error * gate_scale, 1.0), 1).compose(tr), name, [m[q]])
    for (a, b), prop in t["cz"].items():
        if a in m and b in m:
            ta = thermal_relaxation_error(qp[a].t1, min(qp[a].t2, 2 * qp[a].t1), prop.duration)
            tb = thermal_relaxation_error(qp[b].t1, min(qp[b].t2, 2 * qp[b].t1), prop.duration)
            nm.add_quantum_error(depolarizing_error(min(prop.error * 4 / 3 * gate_scale, 1.0), 2).compose(ta.expand(tb)),
                                 "cz", [m[a], m[b]])
    out = QuantumCircuit(c.num_qubits)
    for ins in c.data:
        qi = [c.find_bit(x).index for x in ins.qubits]
        nmn = ins.operation.name
        if nmn == "delay":
            q = act[qi[0]]
            out.append(thermal_relaxation_error(qp[q].t1, min(qp[q].t2, 2 * qp[q].t1),
                                                float(ins.operation.duration) * t.dt).to_instruction(), qi)
            continue
        out.append(ins.operation, qi)
        if coh is not None:
            if nmn == "cz":
                e = tuple(sorted(act[i] for i in qi))
                out.append(RZZGate(coh["zz"][e]), qi)
            elif nmn == "sx":
                out.append(RXGate(coh["rx"][act[qi[0]]]), qi)
    out.save_density_matrix()
    sim = AerSimulator(method="density_matrix", noise_model=nm, max_parallel_threads=2)   # one tile per process
    rho = np.asarray(sim.run(out, shots=1).result().data()["density_matrix"])
    p = np.real(np.diag(rho)).clip(0)
    n = len(act)
    idx = np.arange(2 ** n)
    key = np.zeros_like(idx)
    for j, q in enumerate(meas_q):
        key |= ((idx >> m[q]) & 1) << j
    pm = np.zeros(2 ** len(meas_q)); np.add.at(pm, key, p)
    ro_scale = 1.5 if scen == "aer2x" else 1.0
    return apply_ro(pm, [t["measure"][(q,)].error * ro_scale for q in meas_q])


def apply_ro(p, eps):
    """Asymmetric read-out per qubit (clbit j = bit j of the index)."""
    n = len(eps)
    P = p.reshape([2] * n)
    for j, e in enumerate(eps):
        e01, e10 = RO_ASYM[0] * e, RO_ASYM[1] * e
        M = np.array([[1 - e01, e10], [e01, 1 - e10]])     # M[obs, true]
        ax = n - 1 - j
        P = np.moveaxis(np.tensordot(M, P, axes=([1], [ax])), 0, ax)
    return P.reshape(-1)


def coherent_params(t, seed=4242):
    rng = np.random.default_rng(seed)
    zz = {tuple(sorted(e)): float(rng.normal(0, 0.04)) for e in sorted({tuple(sorted(k)) for k in t["cz"]})}
    rx = {q: float(rng.normal(0, 0.01)) for q in range(t.num_qubits)}
    return dict(zz=zz, rx=rx)


def jobs_for(plan, circs):
    """First wide circuit containing each (kind, tile index, slot type)."""
    first = {}
    for c, ci in enumerate(plan["design"]["circuits"]):
        if ci["kind"] != "pomiar":
            continue
        for kind, keys in (("9", ci["t9"]), ("4", ci["t4"])):
            for i, k in enumerate(keys):
                first.setdefault((kind, i, k), c)
    return first


_G = {}


def _work(args):
    scen, kind, i = args
    from plan import meas_layout
    plan, circs, t, first = _G["plan"], _G["circs"], _G["t"], _G["first"]
    f = SYM / f"ckpt_{scen}" / f"{kind}{i}.npz"
    if f.exists() and str(np.load(f)["qpy_sha256"]) == plan["qpy_sha256"]:
        return str(f)
    tiles = plan["tiles9"] if kind == "9" else plan["tiles4"]
    mp_ = plan["mpos9"] if kind == "9" else plan["mpos4"]
    tile = tiles[i]
    coh = coherent_params(t) if scen == "koher" else None
    keys = sorted(k for (kd, ii, k) in first if kd == kind and ii == i)
    P = []
    for k in keys:
        sub = tile_subcircuit(circs[first[(kind, i, k)]], tile)
        P.append(noisy_probs(sub, t, meas_layout(tile, mp_), "aer" if scen == "koher" else scen, coh))
    atomic_npz(f, keys=np.array(keys), P=np.array(P), qpy_sha256=np.array(plan["qpy_sha256"]))
    return str(f)


def compute(scen, nproc):
    from plan import load_plan
    plan, circs = load_plan(strict=False)
    t, _ = load_target()
    _G.update(plan=plan, circs=circs, t=t, first=jobs_for(plan, circs))
    (SYM / f"ckpt_{scen}").mkdir(exist_ok=True)
    tasks = [(scen, "9", i) for i in range(plan["n9"])] + [(scen, "4", u) for u in range(plan["n4"])]
    t0 = time.time()
    with mp.get_context("fork").Pool(min(nproc, len(tasks))) as pool:
        for j, f in enumerate(pool.imap_unordered(_work, tasks)):
            log(f"  [{scen}] {j + 1}/{len(tasks)} {f.split('/')[-1]} [{time.time() - t0:.0f} s]")
    out = {}
    for _, kind, i in tasks:
        d = np.load(SYM / f"ckpt_{scen}" / f"{kind}{i}.npz")
        for k, p in zip(d["keys"], d["P"]):
            out[f"{kind}|{i}|{k}"] = p
    atomic_npz(SYM / f"probs_{scen}.npz", qpy_sha256=np.array(plan["qpy_sha256"]), **out)
    return out


def load_probs(scen):
    from plan import load_plan
    plan, _ = load_plan(strict=False)
    if scen in DERIVED:
        base = load_probs("aer")
        d = DERIVED[scen]
        out = {}
        for k, p in base.items():
            kind, i, key = k.split("|", 2)
            if kind == "9" and PR.role(key) == "cel":
                q = p.copy().reshape(16, 2)              # index = anc + 2 * reg  (clbit 0 = ancilla)
                tot = q.sum(1)
                q[:, 0] = np.clip((1 - d) * q[:, 0] + d * tot / 2, 0, tot)
                q[:, 1] = tot - q[:, 0]
                p = q.reshape(-1)
            out[k] = p
        return out
    z = np.load(SYM / f"probs_{scen}.npz")
    # keyed by the circuits (qpy sha256), not by the full plan hash: README / analysis edits do not change the circuits
    if str(z["qpy_sha256"]) != plan["qpy_sha256"]:
        raise SystemExit(f"ERROR: sim/probs_{scen}.npz for other circuits -- remove sim/ckpt_{scen} and recompute from scratch")
    return {k: z[k] for k in z.files if k != "qpy_sha256"}


def kal_probs(t, plan, kind, i, pattern, scen):
    from plan import meas_layout
    tile = (plan["tiles9"] if kind == "9" else plan["tiles4"])[i]
    L = meas_layout(tile, plan["mpos9"] if kind == "9" else plan["mpos4"])
    p = np.zeros(2 ** len(L)); p[sum(int(b) << k for k, b in enumerate(pattern))] = 1
    sc = 1.5 if scen == "aer2x" else 1.0
    return apply_ro(p, [t["measure"][(q,)].error * sc for q in L])


def expected_tables(scen):
    """Per circuit: expected distributions E9[c, t, 32], E4[c, u, 16] (including read-out calibration circuits)."""
    from plan import load_plan
    plan, _ = load_plan(strict=False)
    t, _ = load_target()
    P = load_probs(scen)
    d = plan["design"]
    E9 = np.zeros((d["n_circuits"], plan["n9"], 32)); E4 = np.zeros((d["n_circuits"], plan["n4"], 16))
    for c, ci in enumerate(d["circuits"]):
        for i, k in enumerate(ci["t9"]):
            E9[c, i] = kal_probs(t, plan, "9", i, k, scen) if ci["kind"] == "kal" else P[f"9|{i}|{k}"]
        for u, k in enumerate(ci["t4"]):
            E4[c, u] = kal_probs(t, plan, "4", u, k, scen) if ci["kind"] == "kal" else P[f"4|{u}|{k}"]
    return plan, E9, E4


def synth_counts(scen, rep, seed0=1000):
    plan, E9, E4 = expected_tables(scen)
    rng = np.random.default_rng(seed0 + 97 * rep + sum(map(ord, scen)))
    n = plan["shots"]
    K9 = np.array([[rng.multinomial(n, p / p.sum()) for p in row] for row in E9])
    K4 = np.array([[rng.multinomial(n, p / p.sum()) for p in row] for row in E4])
    f = SYM / f"counts_{scen}_{rep}.npz"
    atomic_npz(f, K9=K9, K4=K4, plan_hash=np.array(plan["plan_hash"]), scen=np.array(scen))
    return f


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scen", default=",".join(BASE_SCEN))
    ap.add_argument("--powt", type=int, default=1)
    ap.add_argument("--procesy", type=int, default=14)
    a = ap.parse_args()
    for s in a.scen.split(","):
        if s in BASE_SCEN:
            compute(s, a.procesy)
        for r in range(a.powt):
            f = synth_counts(s, r)
            log(f"  synthetic counts -> {f.name}")
    log("koniec")
