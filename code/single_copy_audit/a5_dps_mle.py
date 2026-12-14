"""Audit: (1) independent entanglement criterion: DPS k=2 (symmetric PPT extension), max visibility v* for
v rho + (1-v) I/9; v* < 1 => entangled. (2) own MLE (RrhoR) 16x16 on mixture -> PPT state with filter and without filter.
(3) ideal: ensemble4 rho == best_states ref_ikosaedr; Omega has exceptional values 1 (W_sep <= 1)."""
import json, numpy as np, cvxpy as cp
from recon import *
out = {}
r_z = np.load(SRC + "data/ensemble4.npz")["rho"]
out["zespol4_vs_best_states"] = float(np.abs(r_z - ideal()).max())
out["Omega_sv"] = np.linalg.svd(omega(), compute_uv=False).round(12).tolist()
def pt_sub(X, dims, sys):
    # partial transposition of subsystem sys for cvxpy/numpy matrices
    return cp.partial_transpose(X, dims, sys)
def dps2_vstar(r9):
    v = cp.Variable(); X = cp.Variable((27, 27), hermitian=True)
    target = v * r9 + (1 - v) * np.eye(9) / 9
    cons = [X >> 0, cp.partial_trace(X, [3, 3, 3], 2) == target]
    # symetria B <-> B'
    Pm = np.zeros((27, 27))
    for a in range(3):
        for b in range(3):
            for c in range(3):
                Pm[9 * a + 3 * c + b, 9 * a + 3 * b + c] = 1
    cons += [Pm @ X @ Pm.T == X, pt_sub(X, [3, 3, 3], 0) >> 0, pt_sub(X, [3, 3, 3], 2) >> 0]
    prob = cp.Problem(cp.Maximize(v), cons)
    prob.solve(solver="MOSEK")
    return float(v.value), prob.status
ppt_v = lambda r9: None
p = 0.14
rp = (1 - p) * ideal() + p * np.eye(9) / 9
out["dps2_ideal_p0"] = dps2_vstar(ideal())
out["dps2_ideal_p014"] = dps2_vstar(rp)
rb = np.load("data/rho_bar_audit.npy"); r9 = code9(rb); r9 = r9 / np.trace(r9); r9 = (r9 + r9.conj().T) / 2
out["dps2_dane_liniowa"] = dps2_vstar(r9)
print(out, flush=True)
# MLE
K = load_K(); e0, e1 = readout(K); Ai = Ainv_from(e0, e1)
F = np.zeros((len(slots), 81, 16))
np.add.at(F, (T_SLOT, tomo[:, 4]), K[tomo[:, 0], tomo[:, 1]])
F = F / F.sum(2, keepdims=True); F = np.einsum("nij,nsj->nsi", Ai[slot_tile], F)
w = np.array([(1 - p) / 4] * 4 + [p / 9] * 9)
q = sum(w[j] * F[slot_state == j].mean(0) for j in range(13))
q = np.clip(q, 0, None); q /= q.sum(1, keepdims=True)
nset = np.bincount(D["seq"], minlength=81).astype(float); f = q * nset[:, None]; f /= f.sum()
rho = np.eye(16, dtype=complex) / 16
for it in range(4000):
    pr = np.real(np.einsum("sxij,ji->sx", POVM, rho))
    Rm = np.einsum("sx,sxij->ij", f / np.maximum(pr, 1e-15), POVM)
    Rd = (np.eye(16) + 0.5 * Rm) / 1.5
    new = Rd @ rho @ Rd; new /= np.trace(new)
    if np.abs(new - rho).max() < 1e-11: rho = new; break
    rho = new
rho = (rho + rho.conj().T) / 2
out["mle_iter"] = it; out["mle_stats"] = stats(rho)
r9m = code9(rho); r9m /= np.trace(r9m)
out["dps2_mle"] = dps2_vstar((r9m + r9m.conj().T) / 2)
ev = np.linalg.eigvalsh(ptA(code9(rb) / np.trace(code9(rb))))
out["widmo_rhoG_liniowa"] = ev.round(5).tolist()
out["widmo_rho_liniowa"] = np.linalg.eigvalsh(r9).round(5).tolist()
out["widmo_rhoG_ideal_p014"] = np.linalg.eigvalsh(ptA(rp)).round(5).tolist()
json.dump(out, open("data/a5_results.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
