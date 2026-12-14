"""Ensemble of 4 members with equal weights for the icosahedral state rho = Pi_zakres / 4 (rank 4, real).
We search for an orthonormal basis of the range {v_1..v_4} (real), in which each vector has Schmidt rank <= 2
(det of 3x3 matrix = 0). Then rho = (1/4) sum |v_i><v_i| exactly, and each member prepares the circuit RY + CX + U_A x U_B
(7 CZ), as in the feasibility study. Gain versus NNLS ensemble with 16 members with weights 0.001-0.19: 4 equal weights, so in
the balanced project each member receives ~ the same tile-blocks (see design.py).
-> data/ensemble4.npz (V 9x4, q = 1/4, Schmidt values, reconstruction check of rho)."""
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
from common import DANE, FEAS, atomic_npz


def ikosaedr():
    B = np.load(FEAS / "optimisation" / "best_states.npz")
    r = B["ref_ikosaedr"].real
    r = (r + r.T) / 2
    return r / np.trace(r)


def search(r, starts=400, seed=11):
    lam, E = np.linalg.eigh(r)
    E = E[:, lam > 1e-9]
    assert E.shape[1] == 4 and np.allclose(lam[lam > 1e-9], 0.25, atol=1e-9), lam
    iu = np.triu_indices(4, 1)

    def Q(x):
        A = np.zeros((4, 4)); A[iu] = x; A -= A.T
        return expm(A)

    def smin(V):
        return np.array([np.linalg.svd(V[:, i].reshape(3, 3), compute_uv=False)[2] for i in range(4)])

    def f(x):
        V = E @ Q(x)
        return float(sum(np.linalg.det(V[:, i].reshape(3, 3)) ** 2 for i in range(4)))

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(starts):
        res = minimize(f, rng.uniform(-np.pi, np.pi, 6), method="BFGS", options=dict(gtol=1e-16, maxiter=5000))
        if smin(E @ Q(res.x)).max() < 1e-8:
            V = E @ Q(res.x)
            s = np.array([np.linalg.svd(V[:, i].reshape(3, 3), compute_uv=False) for i in range(4)])
            # selection criterion: smallest spread of second Schmidt value (similar circuits), then largest min s2
            score = (s[:, 1].min(), -np.ptp(s[:, 1]))
            if best is None or score > best[0]:
                best = (score, V, s)
    assert best is not None, "no orthonormal basis found with Schmidt rank 2"
    return best[1], best[2]


if __name__ == "__main__":
    r = ikosaedr()
    V, s = search(r)
    rr = sum(np.outer(V[:, i], V[:, i]) for i in range(4)) / 4
    err = np.abs(rr - r).max()
    assert err < 1e-8, err
    assert np.abs(V.T @ V - np.eye(4)).max() < 1e-10
    print("odtworzenie rho: max |diff| = %.1e" % err)
    print("Schmidt values of members:\n", np.round(s, 6))
    atomic_npz(DANE / "ensemble4.npz", V=V, q=np.full(4, 0.25), schmidt=s, rho=r, recon_err=err)
