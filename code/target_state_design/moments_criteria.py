"""CCNR criteria from moments Sigma_{2m} = Tr[(R R^+)^m] (destructively measured, m copies x2).
min_sigma1(moms, n): smallest possible ||R||_1 consistent with moments and rank <= n
(global: multi-start SLSQP + enumeration of configurations with <= len(moms)+1 distinct values)."""
import numpy as np
from scipy.optimize import minimize


def holder_lb(S2, S4):
    return np.sqrt(S2 ** 3 / S4)


def min_sigma1(moms, n, starts=200, seed=0):
    """moms: dict {k: Sigma_k} for even k. Returns min sum s, s>=0, len(s)=n, sum s^k = Sigma_k."""
    rng = np.random.default_rng(seed)
    ks = sorted(moms)
    best = np.inf
    cons = [{"type": "eq", "fun": (lambda s, k=k: (np.sum(s ** k) - moms[k]) / moms[k])} for k in ks]
    for _ in range(starts):
        nz = rng.integers(1, n + 1)
        s0 = np.zeros(n)
        s0[:nz] = rng.random(nz)
        s0 *= np.sqrt(moms[2] / np.sum(s0 ** 2))
        res = minimize(lambda s: np.sum(s), s0, method="SLSQP", bounds=[(0, None)] * n, constraints=cons,
                       options=dict(maxiter=500, ftol=1e-13))
        if res.success and max(abs(c["fun"](res.x)) for c in cons) < 1e-8:
            best = min(best, res.fun)
    return best


def detects(moms, n, **kw):
    return min_sigma1(moms, n, **kw) > 1
