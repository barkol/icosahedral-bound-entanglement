"""Certified lower bound eps = min_{a,b} <ab|P_UPB|ab> (DPS relaxation: k-symmetric extension of PPT to B)
and numerical value (alternating minimization, many starts). Result -> data/eps_upb.json."""
import itertools, json, sys
import numpy as np
import cvxpy as cp
sys.path.insert(0, ".")
from states import tiles, pyramid


def eps_numeric(P, starts=400, seed=0):
    rng = np.random.default_rng(seed)
    T = P.reshape(3, 3, 3, 3)
    best = 1.0
    for _ in range(starts):
        a = rng.standard_normal(3) + 1j * rng.standard_normal(3); a /= np.linalg.norm(a)
        b = rng.standard_normal(3) + 1j * rng.standard_normal(3); b /= np.linalg.norm(b)
        for _ in range(200):
            Ma = np.einsum("b,abcd,d->ac", b.conj(), T, b); a = np.linalg.eigh((Ma + Ma.conj().T) / 2)[1][:, 0]
            Mb = np.einsum("a,abcd,c->bd", a.conj(), T, a); w, U = np.linalg.eigh((Mb + Mb.conj().T) / 2); b = U[:, 0]
        best = min(best, w[0])
    return float(best)


def eps_dps(P, k):
    """min Tr(P sigma) over sigma with k-bosonic extension on B, PPT with respect to every partition (as in wspolne.dps_eps_min)."""
    kol = []
    for occ in itertools.combinations_with_replacement(range(3), k):
        v = np.zeros(3 ** k)
        for p in set(itertools.permutations(occ)):
            v[int("".join(map(str, p)), 3)] = 1
        kol.append(v / np.linalg.norm(v))
    V = np.kron(np.eye(3), np.array(kol).T)
    X = cp.Variable((V.shape[1], V.shape[1]), hermitian=True)
    Om = V @ X @ V.T
    dims = [3] * (k + 1)
    red, dd = Om, list(dims)
    for _ in range(k - 1):
        red = cp.partial_trace(red, dd, axis=len(dd) - 1); dd = dd[:-1]
    cons = [X >> 0, cp.real(cp.trace(X)) == 1]
    for j in range(1, k + 1):
        o = Om
        for ax in range(k + 1 - j, k + 1):
            o = cp.partial_transpose(o, dims, axis=ax)
        cons.append(o >> 0)
    pr = cp.Problem(cp.Minimize(cp.real(cp.trace(P @ red))), cons)
    pr.solve(solver="MOSEK")
    assert pr.status == "optimal", pr.status
    return float(pr.value)


if __name__ == "__main__":
    out = {}
    # check: P = projector onto |00> -> min over products = 0, DPS = 0
    P0 = np.zeros((9, 9)); P0[0, 0] = 1
    assert abs(eps_dps(P0, 2)) < 1e-7
    for nm, f in (("pyramid", pyramid), ("tiles", tiles)):
        r, v = f()
        P = np.eye(9) - 4 * r
        out[nm] = dict(eps_numeric=eps_numeric(P), eps_dps_k2=eps_dps(P, 2), eps_dps_k3=eps_dps(P, 3))
        print(nm, out[nm], flush=True)
    json.dump(out, open("data/eps_upb.json", "w"), indent=1)
