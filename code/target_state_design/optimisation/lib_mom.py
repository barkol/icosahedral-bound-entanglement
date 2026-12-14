"""Fast, exact lower bounds ||R||_1 from moments Sigma_2, Sigma_4 (, Sigma_6) for order <= n.
Lagrange: at minimum each positive s_i satisfies 1 = sum_k k lam_k s^{k-1}; polynomial has <= 2 (for {2,4})
or <= 3 (for {2,4,6}) positive roots (Descartes), so enumeration of configurations suffices
with <= 2 / <= 3 distinct positive values with multiplicities."""
import itertools
import numpy as np
from scipy.optimize import fsolve


def lb24(p2, p4, n):
    best, arg = np.inf, None
    for m in range(1, n + 1):                      # one value
        if abs(p4 - p2 * p2 / m) < 1e-12 * p4:
            v = m * np.sqrt(p2 / m)
            if v < best: best, arg = v, ((m, p2 / m),)
    for m in range(1, n):
        for l in range(1, n - m + 1):
            A = l * l / m + l; B = -2 * p2 * l / m; C = p2 * p2 / m - p4
            disc = B * B - 4 * A * C
            if disc < 0: continue
            for v in ((-B + np.sqrt(disc)) / (2 * A), (-B - np.sqrt(disc)) / (2 * A)):
                u = (p2 - l * v) / m
                if u < -1e-15 or v < -1e-15: continue
                u, v = max(u, 0), max(v, 0)
                val = m * np.sqrt(u) + l * np.sqrt(v)
                if val < best: best, arg = val, ((m, u), (l, v))
    return best, arg


def lb246(p2, p4, p6, n, starts=6, seed=0):
    rng = np.random.default_rng(seed)
    best, arg = np.inf, None
    b2, a2 = lb24(p2, p4, n)                         # two-value configurations compatible with p6
    if a2 is not None and abs(sum(m * u ** 3 for m, u in a2) - p6) < 1e-10 * p6:
        best, arg = b2, a2
    for mult in itertools.combinations_with_replacement(range(1, n + 1), 3):
        if sum(mult) > n: continue
        for perm in set(itertools.permutations(mult)):
            mm = np.array(perm, float)
            def F(x):
                u = x ** 2
                return [(mm @ u - p2) / p2, (mm @ u ** 2 - p4) / p4, (mm @ u ** 3 - p6) / p6]
            for _ in range(starts):
                x0 = np.sqrt(rng.random(3) * p2 / mm.sum() * 2)
                x, info, ier, msg = fsolve(F, x0, full_output=True)
                if ier == 1 and np.max(np.abs(F(x))) < 1e-10:
                    val = mm @ np.abs(x)
                    if val < best: best, arg = val, tuple(zip(perm, np.abs(x) ** 2))
    return best, arg


def multipliers(arg, ks):
    """lam_k with 1 = sum_k k lam_k s^{k-1} for various positive s (least squares)."""
    s = np.array([np.sqrt(u) for _, u in arg if u > 1e-14])
    A = np.array([[k * x ** (k - 1) for k in ks] for x in s])
    lam, *_ = np.linalg.lstsq(A, np.ones(len(s)), rcond=None)
    return lam
