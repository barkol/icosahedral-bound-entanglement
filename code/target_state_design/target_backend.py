"""Snapshot target ibm_kingston (read-only) -> backend for transpilation + Aer noise model + simulation."""
import pickle
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.providers import BackendV2, Options
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDelay

W = Path(__file__).resolve().parent
# target snapshots (read-only): Kingston 02.10 12:37 (K1 task calibration, model validation on work data I);
# Aachen 02.10 12:36 -- target backend of BE experiment (decision of 03.10)
def target_paths(backend="ibm_aachen"):
    d = W.parent / "aachen_20261002" / backend
    return d / f"target_{backend}.pkl", d / f"target_{backend}.meta.json"


class SnapBackend(BackendV2):
    def __init__(self, target, name="ibm_kingston_snap"):
        super().__init__(name=name)
        self._t = target

    @property
    def target(self):
        return self._t

    @property
    def max_circuits(self):
        return None

    @classmethod
    def _default_options(cls):
        return Options()

    def run(self, *a, **k):
        raise RuntimeError("only snapshot")


AACHEN_FRESH = W / "data" / "target_ibm_aachen_20261003.pkl"   # snapshot 03.10 (calibration 07:59), ibm-account


def load_target(backend="ibm_aachen"):
    if backend == "ibm_aachen" and AACHEN_FRESH.exists():
        return pickle.load(open(AACHEN_FRESH, "rb"))
    return pickle.load(open(target_paths(backend)[0], "rb"))


def medians(t):
    g = lambda name: [v.error for v in t[name].values() if v is not None and v.error is not None and v.error < 0.5]
    T1 = [q.t1 for q in t.qubit_properties if q is not None and q.t1]
    T2 = [q.t2 for q in t.qubit_properties if q is not None and q.t2]
    return dict(cz=float(np.median(g("cz"))), sx=float(np.median(g("sx"))), ro=float(np.median(g("measure"))),
                T1_us=float(np.median(T1) * 1e6), T2_us=float(np.median(T2) * 1e6))


def noise_model(target):
    from qiskit_aer.noise import NoiseModel
    return NoiseModel.from_backend(SnapBackend(target), thermal_relaxation=True)


def durations(target):
    d = target.durations()
    d.update([("y", None, target["x"][(0,)].duration, "s")])
    return d


def active_qubits(qc):
    return sorted({qc.find_bit(q).index for ins in qc.data if ins.operation.name not in ("barrier", "delay")
                   for q in ins.qubits})


def schedule_idle(qc, target):
    """ALAP + PadDelay (idle relaxation visible for Aer); removes delays on unused qubits."""
    S = PassManager([ALAPScheduleAnalysis(durations(target)), PadDelay(durations=durations(target))]).run(qc)
    act = set(active_qubits(qc))
    out = QuantumCircuit(*S.qregs, *S.cregs, name=qc.name, global_phase=S.global_phase)
    for ins in S.data:
        qi = [S.find_bit(x).index for x in ins.qubits]
        if ins.operation.name == "delay" and qi[0] not in act:
            continue
        out.append(ins.operation, qi, [S.find_bit(c).index for c in ins.clbits])
    return out


def compact(qc):
    """Circuit on only active qubits (physical order) + map physical->local."""
    act = active_qubits(qc)
    m = {q: i for i, q in enumerate(act)}
    out = QuantumCircuit(len(act), qc.num_clbits, name=qc.name, global_phase=qc.global_phase)
    for ins in qc.data:
        qi = [qc.find_bit(x).index for x in ins.qubits]
        if any(q not in m for q in qi):
            if ins.operation.name in ("delay", "barrier"):
                continue
            raise RuntimeError("operation on inactive qubit")
        out.append(ins.operation, [m[q] for q in qi], [qc.find_bit(c).index for c in ins.clbits])
    return out, act


def noise_model_sub(target, act):
    """Aer noise model for subset of active qubits (local indices 0..n-1) -- gate errors from target, T1/T2, readout."""
    from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error, thermal_relaxation_error
    nm = NoiseModel(basis_gates=["cz", "rz", "sx", "x", "measure", "delay", "id"])
    m = {q: i for i, q in enumerate(act)}
    qp = target.qubit_properties
    for name in ("sx", "x"):
        for (q,), prop in target[name].items():
            if q in m and prop is not None and prop.error is not None:
                T1, T2 = qp[q].t1, min(qp[q].t2, 2 * qp[q].t1)
                tr = thermal_relaxation_error(T1, T2, prop.duration)
                dep = depolarizing_error(min(2 * prop.error, 1.0), 1)   # r = lambda (d-1)/d, d = 2
                nm.add_quantum_error(dep.compose(tr), name, [m[q]])
    for (a, b), prop in target["cz"].items():
        if a in m and b in m and prop is not None and prop.error is not None:
            ta = thermal_relaxation_error(qp[a].t1, min(qp[a].t2, 2 * qp[a].t1), prop.duration)
            tb = thermal_relaxation_error(qp[b].t1, min(qp[b].t2, 2 * qp[b].t1), prop.duration)
            p = min(prop.error * 4 / 3, 1.0)       # r = 3 lambda / 4 (d = 4); T1/T2 added separately (conservative)
            nm.add_quantum_error(depolarizing_error(p, 2).compose(ta.expand(tb)), "cz", [m[a], m[b]])
    for (q,), prop in target["measure"].items():
        if q in m and prop is not None and prop.error is not None:
            e = prop.error
            nm.add_readout_error(ReadoutError([[1 - e, e], [e, 1 - e]]), [m[q]])
    return nm


def run_noisy(qc_isa, target, shots, seed=1, idle=True, noise=True, method="automatic"):
    """Aer circuit ISA simulation: (optional) explicit idle windows as T1/T2 relaxation, gate errors, readout.
    Returns counts (keys as in qiskit: clbit 0 on the right)."""
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import thermal_relaxation_error
    qc = schedule_idle(qc_isa, target) if idle else qc_isa
    c, act = compact(qc)
    dt = target.dt
    qp = target.qubit_properties
    out = QuantumCircuit(c.num_qubits, c.num_clbits, global_phase=c.global_phase)
    for ins in c.data:
        qi = [c.find_bit(x).index for x in ins.qubits]
        if ins.operation.name == "delay":
            if noise:
                q = act[qi[0]]
                tau = float(ins.operation.duration) * dt
                out.append(thermal_relaxation_error(qp[q].t1, min(qp[q].t2, 2 * qp[q].t1), tau).to_instruction(), qi)
            continue
        out.append(ins.operation, qi, [c.find_bit(x).index for x in ins.clbits])
    sim = AerSimulator(method=method, noise_model=noise_model_sub(target, act) if noise else None, seed_simulator=seed)
    return sim.run(out, shots=shots).result().get_counts(), act


def noisy_dm(qc_isa, target, idle=True):
    """Density (local indices = physical order of active qubits) after BE circuit without measurements, gate noise + idle.
    Returns (rho, act). Readout added separately (readout_probs)."""
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import thermal_relaxation_error
    qc = qc_isa.remove_final_measurements(inplace=False)
    qc = schedule_idle(qc, target) if idle else qc
    c, act = compact(qc)
    qp = target.qubit_properties
    out = QuantumCircuit(c.num_qubits, global_phase=c.global_phase)
    for ins in c.data:
        qi = [c.find_bit(x).index for x in ins.qubits]
        if ins.operation.name == "delay":
            q = act[qi[0]]
            out.append(thermal_relaxation_error(qp[q].t1, min(qp[q].t2, 2 * qp[q].t1),
                                                float(ins.operation.duration) * target.dt).to_instruction(), qi)
            continue
        if ins.operation.name == "measure":
            raise RuntimeError("measurement inside circuit")
        out.append(ins.operation, qi)
    out.save_density_matrix()
    sim = AerSimulator(method="density_matrix", noise_model=noise_model_sub(target, act))
    rho = sim.run(out, shots=1).result().data()["density_matrix"]
    return np.asarray(rho), act


def readout_eps(target, qubits):
    return [target["measure"][(q,)].error for q in qubits]


def apply_readout(p, eps):
    """p: distribution on n qubits (little-endian index on local qubits), symmetric readout error per qubit."""
    n = len(eps)
    P = p.reshape([2] * n)          # os 0 = oldest qubit (n-1)
    for j, e in enumerate(eps):
        ax = n - 1 - j
        M = np.array([[1 - e, e], [e, 1 - e]])
        P = np.moveaxis(np.tensordot(M, P, axes=([1], [ax])), 0, ax)
    return P.reshape(-1)
