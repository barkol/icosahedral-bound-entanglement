"""Independent audit library for this article (author B, theory).
Conventions transcribed simply from the supplementary derivations, not copied from authors' code:

  SI eq. (S3):  R(rho)_{(i,k),(j,l)} = rho_{(i,j),(k,l)}
     i.e. row = (index A from rho row, index A from rho column)
          column = (index B from rho row, index B from rho column)
  rho has indices rho_{(a,b),(a',b')},  a,a' in d_A;  b,b' in d_B
  => R is d_A^2 x d_B^2,  R_{(a,a'),(b,b')} = rho_{(a,b),(a',b')}

  (rho^{T_A})_{(a,b),(a',b')} = rho_{(a',b),(a,b')}
  (rho^{T_B})_{(a,b),(a',b')} = rho_{(a,b'),(a',b)}

Everything allows d_A != d_B (test "stronger than shown").
"""
import numpy as np
from scipy import linalg
from scipy.optimize import linear_sum_assignment
import sys, os, time

KAT = os.path.dirname(os.path.abspath(__file__))


def log_do(nazwa):
    """Returns a logging function that writes to stdout and to a file."""
    sciezka = os.path.join(KAT, nazwa)
    f = open(sciezka, "a")
    f.write("\n=== start %s ===\n" % time.strftime("%Y-%m-%d %H:%M:%S"))

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        f.write(s + "\n")
        f.flush()
    return log


# ------------------------------------------------------------------ mapy
def realign(rho, dA, dB):
    """R_{(a,a'),(b,b')} = rho_{(a,b),(a',b')}; ksztalt dA^2 x dB^2."""
    t = np.asarray(rho).reshape(dA, dB, dA, dB)          # [a,b,a',b']
    return t.transpose(0, 2, 1, 3).reshape(dA * dA, dB * dB)


def ptrans_A(rho, dA, dB):
    t = np.asarray(rho).reshape(dA, dB, dA, dB)
    return t.transpose(2, 1, 0, 3).reshape(dA * dB, dA * dB)


def ptrans_B(rho, dA, dB):
    t = np.asarray(rho).reshape(dA, dB, dA, dB)
    return t.transpose(0, 3, 2, 1).reshape(dA * dB, dA * dB)


def swap_perm(d):
    """S |i,k> = |k,i> na przestrzeni d^2."""
    S = np.zeros((d * d, d * d))
    for i in range(d):
        for k in range(d):
            S[k * d + i, i * d + k] = 1.0
    return S


def bazy_P(d):
    """Basis of the symmetric sector (d(d+1)/2) and antisymmetric (d(d-1)/2)
    permutation swap S to R^{d^2}. Orthogonal columns."""
    sym, anti = [], []
    for i in range(d):
        for k in range(i, d):
            v = np.zeros(d * d)
            if i == k:
                v[i * d + i] = 1.0
                sym.append(v)
            else:
                v[i * d + k] = 1 / np.sqrt(2)
                v[k * d + i] = 1 / np.sqrt(2)
                sym.append(v)
                w = np.zeros(d * d)
                w[i * d + k] = 1 / np.sqrt(2)
                w[k * d + i] = -1 / np.sqrt(2)
                anti.append(w)
    return np.array(sym).T, np.array(anti).T


def sektory_R(rho, d):
    """For d_A=d_B=d: returns (R, R_plus, R_minus, mixed_block_norm)."""
    R = realign(rho, d, d)
    Bs, Ba = bazy_P(d)
    Rp = Bs.T @ R @ Bs
    Rm = Ba.T @ R @ Ba
    mix1 = Ba.T @ R @ Bs
    mix2 = Bs.T @ R @ Ba
    mix = max(np.linalg.norm(mix1), np.linalg.norm(mix2))
    return R, Rp, Rm, mix


def Gk(M, k):
    return float(np.real(np.sum(linalg.eigvals(M) ** k)))


def Sigmak(M, k):
    return float(np.sum(linalg.svdvals(M) ** k))


# ------------------------------------------------------------------ states
def chessboard(a, b, c, d, m, n):
    """Bruss-Peres wg SI eq. (S...): s=ac/n, t=ad/m."""
    s = a * c / n
    t = a * d / m

    def ket(lst):
        v = np.zeros(9)
        for coef, (i, j) in lst:
            v[3 * i + j] += coef
        return v
    v1 = ket([(m, (0, 0)), (s, (0, 2)), (n, (1, 1))])
    v2 = ket([(a, (0, 1)), (b, (1, 0)), (c, (1, 2))])
    v3 = ket([(n, (0, 0)), (-m, (1, 1)), (t, (2, 0))])
    v4 = ket([(b, (0, 1)), (-a, (1, 0)), (d, (2, 1))])
    rho = sum(np.outer(v, v) for v in (v1, v2, v3, v4))
    return rho / np.trace(rho)


def tiles():
    e = np.eye(3)

    def pv(x, y):
        return np.kron(x / np.linalg.norm(x), y / np.linalg.norm(y))
    psi = [pv(e[0], e[0] - e[1]), pv(e[2], e[1] - e[2]), pv(e[0] - e[1], e[2]),
           pv(e[1] - e[2], e[0]), pv(e[0] + e[1] + e[2], e[0] + e[1] + e[2])]
    P = sum(np.outer(p, p) for p in psi)
    return (np.eye(9) - P) / 4.0


def horodecki(a):
    """SI eq. (S...) - 9x9 matrix copied from the SI printout."""
    M = np.zeros((9, 9))
    for i in [0, 1, 2, 3, 4, 5, 7]:
        M[i, i] = a
    M[6, 6] = (1 + a) / 2
    M[8, 8] = (1 + a) / 2
    for i, j in [(0, 4), (0, 8), (4, 8)]:
        M[i, j] = M[j, i] = a
    cc = np.sqrt(1 - a ** 2) / 2
    M[6, 8] = M[8, 6] = cc
    return M / (8 * a + 1)


def sep_losowy(rng, dA=3, dB=3, N=6, rzecz=False):
    rho = np.zeros((dA * dB, dA * dB), dtype=complex)
    p = rng.dirichlet(np.ones(N))
    for k in range(N):
        if rzecz:
            a = rng.normal(size=dA) + 0j
            b = rng.normal(size=dB) + 0j
        else:
            a = rng.normal(size=dA) + 1j * rng.normal(size=dA)
            b = rng.normal(size=dB) + 1j * rng.normal(size=dB)
        v = np.kron(a / np.linalg.norm(a), b / np.linalg.norm(b))
        rho += p[k] * np.outer(v, v.conj())
    return rho


def losowy_stan(rng, dA, dB, rank=None):
    d = dA * dB
    r = rank or d
    X = rng.normal(size=(d, r)) + 1j * rng.normal(size=(d, r))
    rho = X @ X.conj().T
    return rho / np.trace(rho).real


# ------------------------------------------------------------------ gap F
def projektor_obrazu(rho, tol=1e-9):
    H = (np.asarray(rho, dtype=complex) + np.asarray(rho, dtype=complex).conj().T) / 2
    w, V = linalg.eigh(H)
    keep = w > tol * max(1.0, w.max())
    Vk = V[:, keep]
    return Vk @ Vk.conj().T, int(keep.sum())


def luka_F(rho, dA=3, dB=3, n_start=200, seed=0, it_max=800, zwroc_hist=False):
    """F(rho) = 1 - max_{a,b} <ab|P_range|ab>. Alternating maximization
    (each step = largest eigenvector of dA x dA or dB x dB),
    n_start random starts. Returns (F, rank, number_of_starts_reaching_max,
    [optionally list of values from each start])."""
    P, rk = projektor_obrazu(rho)
    P4 = P.reshape(dA, dB, dA, dB)
    rng = np.random.default_rng(seed)
    best = -1.0
    hist = []
    for st in range(n_start):
        a = rng.normal(size=dA) + 1j * rng.normal(size=dA)
        b = rng.normal(size=dB) + 1j * rng.normal(size=dB)
        a /= np.linalg.norm(a)
        b /= np.linalg.norm(b)
        val_old = -1.0
        val = -1.0
        for it in range(it_max):
            Mb = np.einsum("b,abcd,d->ac", b.conj(), P4, b)
            w, U = linalg.eigh((Mb + Mb.conj().T) / 2)
            a = U[:, -1]
            Ma = np.einsum("a,abcd,c->bd", a.conj(), P4, a)
            w, U = linalg.eigh((Ma + Ma.conj().T) / 2)
            b = U[:, -1]
            val = float(w[-1])
            if val - val_old < 1e-16:
                break
            val_old = val
        hist.append(val)
        best = max(best, val)
    hist = np.array(hist)
    trafienia = int(np.sum(hist > best - 1e-10))
    F = max(0.0, 1.0 - best)
    if zwroc_hist:
        return F, rk, trafienia, hist
    return F, rk, trafienia


def ranga(rho, tol=1e-9):
    w = linalg.eigvalsh((np.asarray(rho, dtype=complex) + np.asarray(rho, dtype=complex).conj().T) / 2)
    return int(np.sum(w > tol * max(1.0, w.max())))
