"""V3 (additional note): classically correlated states sum_i p_i |e_i e_i><e_i e_i| have C_k = 0 always, and D_k = 0 only in the real basis. Copy of the calculation from supporting_checks/V3/cc.py, extended with C_k and several randomizations; result -> cc_Dk.json."""
import json, os, numpy as np
from scipy.stats import unitary_group, ortho_group
def R(r): return r.reshape(3, 3, 3, 3).transpose(0, 2, 1, 3).reshape(9, 9)
def pt(r): return r.reshape(3, 3, 3, 3).transpose(2, 1, 0, 3).reshape(9, 9)
out = {}
for kind in ("real", "complex"):
    Dmax, Dmin, Cmax = 0.0, np.inf, 0.0
    for s in range(20):
        rng = np.random.default_rng(s)
        U = ortho_group.rvs(3, random_state=s) if kind == "real" else unitary_group.rvs(3, random_state=s)
        p = rng.dirichlet(np.ones(3)); r = np.zeros((9, 9), complex)
        for i in range(3):
            v = np.kron(U[:, i], U[:, i]); r += p[i] * np.outer(v, v.conj())
        M = R(r); sv = np.linalg.svd(M, compute_uv=False); ev = np.linalg.eigvalsh(r); evp = np.linalg.eigvalsh(pt(r))
        for k in (1, 2, 3):
            D = (sv ** k).sum() - np.real(np.trace(np.linalg.matrix_power(M, k)))
            Dmax, Dmin = max(Dmax, abs(D)), min(Dmin, abs(D))
        for k in (3, 4):
            Cmax = max(Cmax, abs((evp ** k).sum() - (ev ** k).sum()))
    out[kind] = dict(Dk_max=Dmax, Dk_min=Dmin, Ck_max=Cmax)
print(out); json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cc_Dk.json"), "w"), indent=1)
