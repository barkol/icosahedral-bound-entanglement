"""BE states and tools (shared across entire directory). No side effects on import."""
import itertools
import numpy as np


def realign(r, dA, dB):
    """R_{(i j),(k l)} = rho_{(i k),(j l)}; i,j in A; k,l in B (konwencja pracy II)."""
    return r.reshape(dA, dB, dA, dB).transpose(0, 2, 1, 3).reshape(dA * dA, dB * dB)


def pt_A(r, dA, dB):
    return r.reshape(dA, dB, dA, dB).transpose(2, 1, 0, 3).reshape(dA * dB, dA * dB)


def sv(r, dA, dB):
    return np.linalg.svd(realign(r, dA, dB), compute_uv=False)


def tiles():
    v = []
    e = np.eye(3)
    v.append(np.kron(e[0], (e[0] - e[1]) / np.sqrt(2)))
    v.append(np.kron((e[0] - e[1]) / np.sqrt(2), e[2]))
    v.append(np.kron(e[2], (e[1] - e[2]) / np.sqrt(2)))
    v.append(np.kron((e[1] - e[2]) / np.sqrt(2), e[0]))
    v.append(np.kron(np.ones(3), np.ones(3)) / 3)
    P = sum(np.outer(x, x) for x in v)
    return (np.eye(9) - P) / 4, v


def pyramid():
    h = 0.5 * np.sqrt(1 + np.sqrt(5))
    w = [np.array([np.cos(2 * np.pi * j / 5), np.sin(2 * np.pi * j / 5), h]) for j in range(5)]
    w = [x / np.linalg.norm(x) for x in w]
    v = [np.kron(w[j], w[2 * j % 5]) for j in range(5)]
    P = sum(np.outer(x, x) for x in v)
    return (np.eye(9) - P) / 4, v


def horodecki33(a):
    M = np.zeros((9, 9))
    for i in (0, 4, 8):
        for j in (0, 4, 8):
            M[i, j] = a
    for i in (1, 2, 3, 5, 7):
        M[i, i] = a
    M[6, 6] = M[8, 8] = (1 + a) / 2
    M[6, 8] = M[8, 6] = np.sqrt(1 - a * a) / 2
    return M / (8 * a + 1)


def horodecki24(b):
    """Horodecki 2x4 (PLA 232, 333 (1997)); index 4*a + b, A = qubit, B = ququart."""
    M = np.zeros((8, 8))
    for i in range(7):
        M[i, i] = b
    M[4, 4] = M[7, 7] = (1 + b) / 2
    M[4, 7] = M[7, 4] = np.sqrt(1 - b * b) / 2
    for i in range(3):
        M[i, i + 5] = M[i + 5, i] = b
    M[3, 3] = b
    return M / (7 * b + 1)


def chess(a, b, c, d, m, n):
    s = a * c / n
    t = a * d / m
    vs = [np.array([m, 0, s, 0, n, 0, 0, 0, 0.]), np.array([0, a, 0, b, 0, c, 0, 0, 0.]),
          np.array([n, 0, 0, 0, -m, 0, t, 0, 0.]), np.array([0, b, 0, -a, 0, 0, 0, d, 0.])]
    r = sum(np.outer(v, v) for v in vs)
    return r / np.trace(r)


def noise(r, p):
    d = r.shape[0]
    return (1 - p) * r + p * np.eye(d) / d


def check_state(r, dA, dB, tag, ppt=True):
    assert abs(np.trace(r) - 1) < 1e-9, (tag, "trace")
    assert np.abs(r - r.conj().T).max() < 1e-10, (tag, "herm")
    assert np.linalg.eigvalsh(r).min() > -1e-9, (tag, "psd")
    if ppt:
        assert np.linalg.eigvalsh(pt_A(r, dA, dB)).min() > -1e-9, (tag, "PPT")


# ---------------------------------------------------------------- permutation moments
def perm_moment(r, dA, dB, piA, piB):
    """Tr[rho^{(x)k} (P_A(piA) (x) P_B(piB))], P(pi)|x_1..x_k> = |x_{pi^{-1}(1)}..>.
    Calculated via contractions: sum prod_c rho[a_c b_c ; a_{piA(c)} b_{piB(c)}]."""
    k = len(piA)
    T = r.reshape(dA, dB, dA, dB)
    letters = iter("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
    a = [next(letters) for _ in range(k)]
    b = [next(letters) for _ in range(k)]
    subs = ",".join(a[c] + b[c] + a[piA[c]] + b[piB[c]] for c in range(k))
    return np.einsum(subs + "->", *([T] * k), optimize=True)


def perm_operator(dims_copy, k, pi):
    """Permutation copy matrix (for tests on small dimensions): |x_1..x_k> -> |x_pi(1)...>"""
    d = dims_copy
    N = d ** k
    P = np.zeros((N, N))
    for idx in itertools.product(range(d), repeat=k):
        out = tuple(idx[pi[c]] for c in range(k))
        P[np.ravel_multi_index(out, [d] * k), np.ravel_multi_index(idx, [d] * k)] = 1
    return P
