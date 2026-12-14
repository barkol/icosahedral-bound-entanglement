"""Common tools for studying gap F (04.10.2026). No side effects except creating directories data/ logs/.
Directories single_copy_experiment and target_state_design are only READ (sys.dont_write_bytecode)."""
import itertools, json, os, sys, time
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
WARSZ = HERE.parent
MUX = WARSZ / "single_copy_experiment"
FEAS = WARSZ / "target_state_design"
DANE = HERE / "data"; LOGI = HERE / "logs"
for _d in (DANE, LOGI):
    _d.mkdir(exist_ok=True)

JOB = "db0cks6p9f3c73dakfeg"
ALPHA5 = 2.866515718791939e-07            # jednostronne 5 sigma


def log_to(path):
    f = open(path, "a")

    def log(*a):
        s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
        print(s, flush=True); f.write(s + "\n"); f.flush()
    return log


def atomic_json(path, obj):
    path = Path(path); tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(tmp, path)


def atomic_npz(path, **arr):
    path = Path(path); tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arr); os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ states
def ikosaedr():
    """rho_ico = (I - P_jadro)/4, 9x9 real, index 3a + b (A first). Same as in ensemble4.npz (checked)."""
    phi = (1 + np.sqrt(5)) / 2
    V = [(0, 1, phi), (0, -1, phi), (1, phi, 0), (-1, phi, 0), (phi, 0, 1), (phi, 0, -1)]
    V = [np.array(v) / np.linalg.norm(v) for v in V]
    sig = (0, 1, 4, 5, 3, 2)
    M = np.array([np.kron(V[i], V[sig[i]]) for i in range(6)]).T
    Q, s, _ = np.linalg.svd(M, full_matrices=False)
    Q = Q[:, s > 1e-9]; assert Q.shape[1] == 5
    return (np.eye(9) - Q @ Q.T) / 4


def rho_ico_eksperyment():
    """rho from data/ensemble4.npz experiment (code base as in analysis.code9: i = 3a + b)."""
    return np.load(MUX / "data" / "ensemble4.npz")["rho"]


def chess(a, b, c, d, m, n):
    s = a * c / n; t = a * d / m
    vs = [np.array([m, 0, s, 0, n, 0, 0, 0, 0.]), np.array([0, a, 0, b, 0, c, 0, 0, 0.]),
          np.array([n, 0, 0, 0, -m, 0, t, 0, 0.]), np.array([0, b, 0, -a, 0, 0, 0, d, 0.])]
    r = sum(np.outer(v, v) for v in vs)
    return r / np.trace(r)


def ptA(r, d=3):
    return r.reshape(d, d, d, d).transpose(2, 1, 0, 3).reshape(d * d, d * d)


def range_proj(r, rank=None, tol=1e-9):
    w, U = np.linalg.eigh((r + r.conj().T) / 2)
    idx = np.argsort(w)[::-1]
    w, U = w[idx], U[:, idx]
    k = rank if rank is not None else int(np.sum(w > tol))
    return U[:, :k] @ U[:, :k].conj().T, w


# ------------------------------------------------------------------------------------------------ gap F
def F_numeric(K, starts=200, iters=300, seed=0, dA=3, dB=3, return_vec=False):
    """min_{a,b} <ab|K|ab> (K = I - P), alternating minimization over complex vectors, many starts.
    Provides UPPER bound min (each value is <ab|K|ab> for a specific product)."""
    rng = np.random.default_rng(seed)
    T = K.reshape(dA, dB, dA, dB)
    best, bv = np.inf, None
    for _ in range(starts):
        b = rng.standard_normal(dB) + 1j * rng.standard_normal(dB); b /= np.linalg.norm(b)
        prev = np.inf
        for it in range(iters):
            Ma = np.einsum("b,abcd,d->ac", b.conj(), T, b); a = np.linalg.eigh((Ma + Ma.conj().T) / 2)[1][:, 0]
            Mb = np.einsum("a,abcd,c->bd", a.conj(), T, a); w, U = np.linalg.eigh((Mb + Mb.conj().T) / 2); b = U[:, 0]
            if prev - w[0] < 1e-14 and it > 5:
                break
            prev = w[0]
        if w[0] < best:
            best, bv = float(w[0]), (a.copy(), b.copy())
    return (best, bv) if return_vec else best


def F_dps(K, k=2, solver="MOSEK"):
    """Strict LOWER bound min_{ab}<ab|K|ab>: min Tr(K sigma) over sigma with k-bosonic extension to B,
    PPT with respect to every cut (relaxation DPS; set of separable is a subset). Code from eps_upb.py (study 03.10)."""
    import cvxpy as cp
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
    pr = cp.Problem(cp.Minimize(cp.real(cp.trace(K @ red))), cons)
    pr.solve(solver=solver)
    if pr.status != "optimal":
        raise RuntimeError(f"DPS: status {pr.status}")
    return float(pr.value)
