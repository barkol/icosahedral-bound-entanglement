"""Common experiment tools with extended SEP class.
Features counted EXACTLY as in the paper dataset (build_v3_with_mn.py); check in smoke().
"""
import json, os, sys, time
import numpy as np
from scipy import linalg

TU = os.path.dirname(os.path.abspath(__file__))
REPO = TU
while not os.path.exists(os.path.join(REPO, "grobner_negativity_chirality_common.py")):
    REPO = os.path.dirname(REPO)
    assert REPO != "/", "repository not found"
sys.path.insert(0, REPO)
from grobner_negativity_chirality_common import quantum_ops as qops, state_generators as sgen  # noqa: E402

D = 9
SMOKE = os.environ.get("SMOKE") == "1"
NAZWY = ["S1", "S2", "G1", "G2", "D1", "D2", "C3", "C4"]
R_GB = 1 / np.sqrt(72)          # Gurvits-Barnum sphere around I/9 (separable states)


class Log:
    def __init__(self, nazwa):
        self.f = open(os.path.join(TU, nazwa), "a")

    def __call__(self, *a):
        s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
        print(s, flush=True); self.f.write(s + "\n"); self.f.flush()


def zapisz_json(sciezka, obj):
    tmp = sciezka + ".tmp"
    json.dump(obj, open(tmp, "w"), indent=1)
    os.replace(tmp, sciezka)


def zapisz_npz(sciezka, **kw):
    tmp = sciezka + ".tmp.npz"
    np.savez(tmp, **kw)
    os.replace(tmp, sciezka)


# ------------------------------------------------------------------ states
def pt_A(r):
    return r.reshape(3, 3, 3, 3).transpose(2, 1, 0, 3).reshape(D, D)


def marg(r):
    r4 = r.reshape(3, 3, 3, 3)
    return np.einsum("ijkj->ik", r4), np.einsum("ijil->jl", r4)


def pyramid():
    h = 0.5 * np.sqrt(1 + np.sqrt(5))
    v = [np.array([np.cos(2 * np.pi * j / 5), np.sin(2 * np.pi * j / 5), h]) for j in range(5)]
    v = [x / np.linalg.norm(x) for x in v]
    P = sum(np.outer(np.kron(v[j], v[2 * j % 5]), np.kron(v[j], v[2 * j % 5])) for j in range(5))
    return (np.eye(D) - P) / 4


def tiles():
    return sgen.tiles_3x3_be_state()


def horodecki(a):
    return sgen.horodecki_3x3(a)


def chess(p):
    return sgen.chessboard_3x3(*[x + 0j for x in p]).real


def szum(r, e):
    return (1 - e) * r + e * np.eye(D) / D


def los_wektor(rng, rzecz=False):
    v = rng.standard_normal(3) + (0 if rzecz else 1j * rng.standard_normal(3))
    return v / np.linalg.norm(v)


def los_unitarna(rng):
    q, r = np.linalg.qr(rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3)))
    return q * (np.diag(r) / np.abs(np.diag(r)))


def los_stan_1(rng, rank=None):
    rank = rank or int(rng.integers(1, 4))
    X = rng.standard_normal((3, rank)) + 1j * rng.standard_normal((3, rank))
    r = X @ X.conj().T
    return r / np.trace(r).real


def mieszanina_produktow(rng, n, rzecz=False):
    w = rng.dirichlet(np.ones(n))
    r = np.zeros((D, D), complex)
    for k in range(n):
        p = np.kron(los_wektor(rng, rzecz), los_wektor(rng, rzecz))
        r += w[k] * np.outer(p, p.conj())
    return r


# ------------------------------------------------------------------ cechy
def cechy(r):
    R = qops.realignment(r, 3, 3)
    S1, S2 = qops.compute_Sk(R, 1), qops.compute_Sk(R, 2)
    G1, G2 = qops.compute_Gk(R, 1), qops.compute_Gk(R, 2)
    ept, er = linalg.eigvals(pt_A(r)), linalg.eigvals(r)
    C3 = float(np.real(np.sum(ept ** 3) - np.sum(er ** 3)))
    C4 = float(np.real(np.sum(ept ** 4) - np.sum(er ** 4)))
    return [float(S1), float(S2), float(G1), float(G2), float(S1 - G1), float(S2 - G2), C3, C4]


def straznik_stanu(r, etykieta):
    """Entry guard: physical state, PPT (all experiment states are PPT)."""
    assert abs(np.trace(r).real - 1) < 1e-9, (etykieta, "slad")
    assert np.abs(r - r.conj().T).max() < 1e-10, (etykieta, "hermitowskosc")
    assert linalg.eigvalsh((r + r.conj().T) / 2).min() > -1e-9, (etykieta, "dodatniosc")
    assert linalg.eigvalsh(pt_A((r + r.conj().T) / 2)).min() > -1e-9, (etykieta, "PPT")


# ------------------------------------------------------------------ Gilbert + certyfikat
def gilbert_sigma(rho, n_iter, rng, n_start=6):
    """Explicit mixture of product states approximating rho (start from I/9)."""
    sig = np.eye(D) / D
    for _ in range(n_iter):
        D4 = (rho - sig).reshape(3, 3, 3, 3)
        best, bv = -np.inf, None
        for _ in range(n_start):
            a = los_wektor(rng); b = los_wektor(rng)
            for _ in range(30):
                Ma = np.einsum("b,abcd,d->ac", b.conj(), D4, b)
                a = linalg.eigh((Ma + Ma.conj().T) / 2)[1][:, -1]
                Mb = np.einsum("a,abcd,c->bd", a.conj(), D4, a)
                w, U = linalg.eigh((Mb + Mb.conj().T) / 2); b = U[:, -1]
            if w[-1] > best:
                best, bv = w[-1], np.kron(a, b)
        P = np.outer(bv, bv.conj()); A = P - sig
        p = min(max(np.real(np.vdot(A, rho - sig)) / np.real(np.vdot(A, A)), 0.0), 1.0)
        sig = (1 - p) * sig + p * P
    return sig


def eps_certyfikat(rho0, e0, n_iter, rng):
    """With sigma = Gilbert(noise(rho0, e0)): noise(rho0, e) is separable for e >= e2 (strict).
    rho_e2 = a rho_e0 + (1-a) I/9 = a sigma + (1-a) omega, ||omega - I/9|| = a d/(1-a) = R_GB."""
    rho = szum(rho0, e0)
    sig = gilbert_sigma(rho, n_iter, rng)
    d = float(np.linalg.norm(rho - sig))
    a = R_GB / (R_GB + d)
    return dict(e0=e0, d=d, e_sep=float(1 - (1 - e0) * a))


def dps_eps_min(rho0, k=2):
    """Smallest e at which noise(rho0, e) has k-bosonic extension PPT.
    For e < e_min the state is strictly entangled."""
    import cvxpy as cp, itertools
    kol = []
    for occ in itertools.combinations_with_replacement(range(3), k):
        v = np.zeros(3 ** k)
        for p in set(itertools.permutations(occ)):
            v[int("".join(map(str, p)), 3)] = 1
        kol.append(v / np.linalg.norm(v))
    V = np.kron(np.eye(3), np.array(kol).T)
    X = cp.Variable((V.shape[1], V.shape[1]), hermitian=True); t = cp.Variable()
    Om = V @ X @ V.T; dims = [3] * (k + 1)
    red, dd = Om, list(dims)
    for _ in range(k - 1):
        red = cp.partial_trace(red, dd, axis=len(dd) - 1); dd = dd[:-1]
    cons = [X >> 0, t >= 0, t <= 1, red == (1 - t) * rho0 + t * np.eye(D) / D]
    for j in range(1, k + 1):
        o = Om
        for ax in range(k + 1 - j, k + 1):
            o = cp.partial_transpose(o, dims, axis=ax)
        cons.append(o >> 0)
    pr = cp.Problem(cp.Minimize(t), cons); pr.solve(solver="MOSEK", mosek_params={"MSK_IPAR_NUM_THREADS": 1})
    assert pr.status == "optimal", pr.status
    return float(t.value)
