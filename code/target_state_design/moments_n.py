"""Number of shots for a given significance for moment criteria (multi-copy path), linear propagation:
z(N) = L sqrt(N) / sum_k |g_k| c_k / f_k  (optimal shot split N_k ~ |g_k| c_k / f_k).
L: criterion margin, g_k: gradient w.r.t. measured quantity k, c_k: Neyman factor (~1, short.py), f_k: hardware factor."""
import sys
import numpy as np
from scipy.optimize import fsolve
sys.path.insert(0, ".")
from states import pyramid, tiles, sv
from criterion_liu import terms, margin, NAMES, COPIES


def lb246_pyramid():
    s = sv(pyramid()[0], 3, 3)
    x0 = np.array([s[0], s[1], s[5]]); m = np.array([1, 4, 1])
    M0 = np.array([(s ** k).sum() for k in (2, 4, 6)])

    def lb(M):
        f = lambda x: [(m * x ** k).sum() - Mk for k, Mk in zip((2, 4, 6), M)]
        x = fsolve(f, x0, xtol=1e-14)
        return (m * x).sum()
    g = np.array([(lb(M0 + h * e) - lb(M0 - h * e)) / (2 * h) for e, h in zip(np.eye(3), [1e-7, 1e-8, 1e-9])])
    return lb(M0) - 1, g, np.array([0.75, 0.9963, 0.9998]), [2, 4, 6]


def liu(name):
    r = {"pyramid": pyramid, "tiles": tiles}[name]()[0]
    T = terms(r); L = margin(T)
    g = []
    for k in NAMES:
        Tp, Tm = dict(T), dict(T); Tp[k] += 1e-7; Tm[k] -= 1e-7
        g.append((margin(Tp) - margin(Tm)) / 2e-7)
    return L, np.array(g), np.ones(len(NAMES)), [COPIES[k] for k in NAMES]


def z_of_N(L, g, c, f):
    return lambda N: L * np.sqrt(N) / np.sum(np.abs(g) * c / f)
