"""Multi-copy path (destructive Bell measurements, Sigma_2, Sigma_4, Sigma_6) on ibm_aachen: ISA circuits, CZ counts,
factor f from Aer (+ DD inserted as in dd_ab, only counting), number of shots to 5σ for moment criteria.
Result -> data/multicopy.json (count-if-none; --force)."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, ".")
from target_backend import load_target, SnapBackend, run_noisy
from circuits_be import multicopy_circuit, to_isa, n2q, d2q, parity_from_counts
from ensemble_r2 import build as build_r2
from short import pairings, tuple_value
from states import pyramid

OUT = "data/multicopy.json"


def main(force=False):
    if os.path.exists(OUT) and not force:
        print(open(OUT).read()); return
    t = load_target("ibm_aachen"); bk = SnapBackend(t)
    B, q, _ = build_r2(pyramid()[0])
    res = {}
    for m in (1, 2, 3):
        pA, pB = pairings(m)
        tup = [0] * (2 * m)                         # tuple with large ideal value (same ensemble member)
        vecs = [B[:, i] for i in tup]
        v_id = float(tuple_value(vecs, 3, 3, pA, pB).real)
        qc, pairs = multicopy_circuit(vecs, m, f"S{2*m}")
        # structure: preparation by 2nd order ensemble (5-6 CZ) instead of StatePreparation
        from ensemble_r2 import schmidt2_circuit
        from qiskit import QuantumCircuit
        qc2 = QuantumCircuit(qc.num_qubits, qc.num_clbits)
        for c, v in enumerate(vecs):
            qc2.compose(schmidt2_circuit(v, "p"), qubits=list(range(4 * c, 4 * c + 4)), inplace=True)
        for (x, y) in pairs:
            qc2.cx(x, y); qc2.h(x)
        for i, (x, y) in enumerate(pairs):
            qc2.measure(x, 2 * i); qc2.measure(y, 2 * i + 1)
        best = None
        for seed in range(6):
            isa = to_isa(qc2, bk, seed=20261003 + seed)
            if best is None or n2q(isa) < n2q(best):
                best = isa
        isa = best
        t0 = time.time()
        shots = 20000 if m < 3 else 4000
        c_id, _ = run_noisy(isa, t, 20000, noise=False, idle=False, method="automatic")
        c_n, act = run_noisy(isa, t, shots, method="matrix_product_state" if m == 3 else "automatic")
        z_id, z_n = parity_from_counts(c_id), parity_from_counts(c_n)
        res[f"S{2*m}"] = dict(copies=2 * m, qubits=4 * 2 * m, n2q=n2q(isa), d2q=d2q(isa), n_active=len(act),
                              v_ideal=v_id, z_ideal_sim=z_id, z_noisy=z_n, f_aer=z_n / v_id, f_aer_sd=1 / np.sqrt(shots) / v_id,
                              sim_s=time.time() - t0)
        print(res[f"S{2*m}"], flush=True)
        json.dump(res, open(OUT + ".tmp", "w"), indent=1); os.replace(OUT + ".tmp", OUT)


if __name__ == "__main__":
    main("--force" in sys.argv)
