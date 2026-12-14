"""Values of permutation operators on tuples of own states (pure copies) and Neyman variance factor."""
import itertools
import numpy as np

# pairs (A, B) for Sigma_2m: matchings A: (0 1)(2 3)..., B: (1 2)(3 4)...(2m-1 0) -> alternating cycle of length 2m
def pairings(m):
    k = 2 * m
    pA = [c ^ 1 for c in range(k)]                      # (01)(23)...
    pB = [0] * k
    for c in range(1, k - 1, 2):
        pB[c], pB[c + 1] = c + 1, c
    pB[0], pB[k - 1] = k - 1, 0
    return tuple(pA), tuple(pB)


def tuple_value(vecs, dA, dB, pA, pB):
    """<psi_1...psi_k| P_A(pA) x P_B(pB) |psi_1..psi_k> for pure vectors (generally entangled)."""
    k = len(vecs)
    T = [v.reshape(dA, dB) for v in vecs]
    L = iter("abcdefghijklmnopqrstuvwxyz")
    a = [next(L) for _ in range(k)]
    b = [next(L) for _ in range(k)]
    # sum prod_c conj(psi_c[a_pA(c), b_pB(c)]) psi_c[a_c, b_c]   (rho[x;y] = psi[x] conj psi[y])
    subs = ",".join(a[c] + b[c] for c in range(k)) + "," + ",".join(a[pA[c]] + b[pB[c]] for c in range(k))
    return np.einsum(subs + "->", *T, *[t.conj() for t in T], optimize=True)


def all_tuples(E, lam, dA, dB, m):
    """E: columns = complex vectors, lam: weights. Returns (tuple weights, values) for Sigma_2m."""
    pA, pB = pairings(m)
    n = E.shape[1]
    W, V = [], []
    for t in itertools.product(range(n), repeat=2 * m):
        W.append(np.prod([lam[i] for i in t]))
        V.append(tuple_value([E[:, i] for i in t], dA, dB, pA, pB))
    return np.array(W), np.array(V)
