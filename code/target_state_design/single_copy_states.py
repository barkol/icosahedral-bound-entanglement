"""Stage 1 of the single-copy route (ibm_aachen): choice of the eigenbasis (minimal number of CZ), ISA preparation circuits,
noisy densities (Aer, Aachen target of 03.10) for the eigenstates, the computational states (admixture I/16) and the UPB settings.
Output -> data/single_copy_<stan>.npz (compute-if-missing; --force). Qubit order in the densities: LOGICAL (0,1 = A; 2,3 = B)."""
import json, sys, time
import numpy as np
sys.path.insert(0, ".")
from target_backend import load_target, SnapBackend, noisy_dm, readout_eps
from circuits_be import prep_circuit, to_isa, n2q, d2q, upb_setting, emb9
from ensemble_r2 import build as build_r2, schmidt2_circuit
from states import pyramid, tiles
from qiskit import QuantumCircuit

LAYOUT = [84, 83, 85, 86]          # logical 0..3 -> physical; path a1-a0-b0-b1 = 83-84-85-86 (layout.py)
N_BASES = 40


def logical_dm(qc_isa, t):
    rho, act = noisy_dm(qc_isa, t)
    fl = qc_isa.layout.final_index_layout()          # logical to physical
    loc = [act.index(p) for p in fl[:4]]
    n = len(act)
    assert n == 4, ("active qubits", act)
    # rho in local order (little-endian after act); rearrange to logical
    T = rho.reshape([2] * 8)                          # osie: (q_{n-1}..q0)(q_{n-1}..q0)
    ax = [n - 1 - loc[i] for i in reversed(range(4))]
    T = T.transpose(ax + [a + n for a in ax])
    return T.reshape(16, 16), [fl[i] for i in range(4)]


def main(name, force=False):
    out = f"data/single_copy_{name}.npz"
    import os
    if os.path.exists(out) and not force:
        print("cache", out); return
    t = load_target("ibm_aachen"); bk = SnapBackend(t)
    r, upb = {"pyramid": pyramid, "tiles": tiles}[name]()
    lam, E = np.linalg.eigh(r); E = E[:, lam > 1e-9]; lam = lam[lam > 1e-9]
    # ensemble of vectors with Schmidt rank 2 (5-6 CZ per circuit instead of 20 for StatePreparation)
    B, lam, res = build_r2(r)
    assert res < 1e-12
    isas = [to_isa(schmidt2_circuit(B[:, i], f"{name}_z{i}"), bk, layout=LAYOUT) for i in range(B.shape[1])]
    print("zespol", B.shape[1], "CZ", [n2q(c) for c in isas], flush=True)
    rhos, fls = [], []
    for c in isas:
        rr, fl = logical_dm(c, t); rhos.append(rr); fls.append(fl)
    # computational states |x> (16) -- admixture I/16 by dominance; only X gates (error ~2e-4) -> ideal,
    # readout counted in measurement model
    comp = [np.diag(np.eye(16)[x]).astype(complex) for x in range(16)]
    # UPB settings: rotation (a_j, b_j) -> (0,0), full density simulation with rotation gates, for each eigenstate
    # output distributions stored as density diagonal (readout counted later)
    upb_vecs = []
    for v in upb:
        M = v.reshape(3, 3); U_, s_, Vh = np.linalg.svd(M)
        assert s_[1] < 1e-9, "UPB not productive"
        upb_vecs.append((U_[:, 0] * np.sqrt(s_[0]), Vh[0] * np.sqrt(s_[0])))
    nm_ = B.shape[1]
    P_upb = np.zeros((nm_, 5, 16)); n2q_upb = np.zeros((nm_, 5), int)
    for i in range(nm_):
        for j, (a, b) in enumerate(upb_vecs):
            qc = upb_setting(schmidt2_circuit(B[:, i], "e"), a.real, b.real, str(j)).remove_final_measurements(inplace=False)
            isa = to_isa(qc, bk, layout=LAYOUT)
            rr, _ = logical_dm(isa, t)
            P_upb[i, j] = np.real(np.diag(rr)); n2q_upb[i, j] = n2q(isa)
    np.savez(out + ".tmp.npz", lam=lam, B=B, rhos=np.array(rhos), comp=np.array(comp), P_upb=P_upb, n2q_upb=n2q_upb,
             n2q_prep=np.array([n2q(c) for c in isas]), d2q_prep=np.array([d2q(c) for c in isas]),
             final_layouts=np.array(fls), ro_eps=np.array([readout_eps(t, fl) for fl in fls]),
             upb_a=np.array([a for a, b in upb_vecs]).real, upb_b=np.array([b for a, b in upb_vecs]).real)
    os.replace(out + ".tmp.npz", out)
    print("zapisano", out, "CZ prep", [n2q(c) for c in isas], "CZ upb", n2q_upb.tolist())


if __name__ == "__main__":
    for nm in sys.argv[1:] or ["pyramid", "tiles"]:
        if nm != "--force":
            main(nm, "--force" in sys.argv)
