"""V2a (R1): do Horodecki 3x3 states violate the range criterion P. Horodecki (1997)?
Criterion: sigma separable => there exists a set {|e_i f_i>} spanning R(rho), such that {|e_i f_i^*>} spans R(rho^{T_B}).
Test: we search all product vectors |e f> in R(rho) with |e f^*> in R(rho^{T_B}) (minimization
G = <ef|(1-P)|ef> + <ef*|(1-P')|ef*>, many starts), collect solutions G<1e-12 and compute the dimension of their span.
Parallel: F(rho) (range alone, without separability condition) and the dimension of the span of product vectors in R(rho)."""
import os  # needed by the relative paths below
import sys, json, numpy as np
from scipy.optimize import minimize
sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../theory_checks")))
from common import horodecki, ptrans_B, projektor_obrazu
OUT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "v2a.json"))

def wek(x):
    e = x[0:3] + 1j * x[3:6]; f = x[6:9] + 1j * x[9:12]
    return e / np.linalg.norm(e), f / np.linalg.norm(f)

def szukaj(P, Pp, n_start, rng, z_sprz=True):
    Q, Qp = np.eye(9) - P, np.eye(9) - Pp
    def G(x):
        e, f = wek(x); v = np.kron(e, f); g = np.real(v.conj() @ Q @ v)
        if z_sprz:
            w = np.kron(e, f.conj()); g += np.real(w.conj() @ Qp @ w)
        return g
    sol, vals = [], []
    for _ in range(n_start):
        r = minimize(G, rng.standard_normal(12), method="BFGS", options={"gtol": 1e-14, "maxiter": 4000})
        vals.append(r.fun)
        if r.fun < 1e-12:
            e, f = wek(r.x); sol.append(np.kron(e, f))
    vals = np.array(vals)
    dim = int(np.linalg.matrix_rank(np.array(sol).T, tol=1e-6)) if sol else 0
    return float(vals.min()), len(sol), dim

wyn = {}
rng = np.random.default_rng(11)
for a in (0.1, 0.3, 0.5, 0.7, 0.9):
    r = horodecki(a)
    P, rk = projektor_obrazu(r); Pp, rkp = projektor_obrazu(ptrans_B(r, 3, 3))
    g_min, n_g, dim_g = szukaj(P, Pp, 300, rng, True)
    f_min, n_f, dim_f = szukaj(P, Pp, 300, rng, False)
    wyn[str(a)] = dict(rank=rk, rank_TB=rkp, G_min=g_min, n_rozw_G=n_g, dim_span_G=dim_g,
                       F_min=f_min, n_rozw_F=n_f, dim_span_F=dim_f)
    print(a, wyn[str(a)], flush=True)
    json.dump(wyn, open(OUT, "w"), indent=1)
