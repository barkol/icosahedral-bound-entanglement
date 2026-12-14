"""V1 checks for T3 (Sigma_1 non-polynomial), T5 (R_- vs PT), T6 (sup dG3 on SEP), T8 (kappa, degeneracy)."""
import numpy as np
from scipy.optimize import minimize
from v1_lib import *

rng = np.random.default_rng(20261001)
out = []
log = lambda s: (print(s), out.append(s))

# ---------- T5: ||R_-||_F = 1/2 ||rho - rho^TA||_F for real rho ----------
err = 0
for _ in range(500):
    X = rng.normal(size=(9, 9 if rng.random() < .5 else rng.integers(1, 9)))
    rho = X @ X.T; rho /= np.trace(rho)
    err = max(err, abs(np.linalg.norm(Rminus(rho)) - 0.5 * np.linalg.norm(rho - pt_A(rho))))
log(f"T5: max | ||R_-||_F - 0.5||rho-rho^TA||_F | over 500 real states = {err:.2e}")
# chessboard PT-invariance
e2 = 0
for _ in range(500):
    p = rng.uniform(-3, 3, size=6)
    rho = chessboard(*p)
    e2 = max(e2, np.linalg.norm(rho - pt_A(rho)), np.linalg.norm(Rminus(rho)))
log(f"T5: chessboard (500 random real params): max ||rho - rho^TA||, ||R_-|| = {e2:.2e}")
T = tiles()
log(f"T5: Tiles ||rho-rho^TA|| = {np.linalg.norm(T-pt_A(T)):.3e}, ||R_-|| = {np.linalg.norm(Rminus(T)):.3e}")
# sigma_star
a = np.array([1, 1j, 0]) / np.sqrt(2)
ps = np.kron(a, a); pc = ps.conj()
ss = 0.5 * (np.outer(ps, ps.conj()) + np.outer(pc, pc.conj()))
log(f"T5/T6: sigma_star real? {np.allclose(ss.imag,0)}  ||R_-||={np.linalg.norm(Rminus(ss.real)):.6f}  "
    f"0.5||s-s^TA||={0.5*np.linalg.norm(ss-pt_A(ss)):.6f}  dG3={dG(ss,3):.6f}")

# ---------- T6: maximize |dG3| over separable states (complex mixtures, K terms) ----------
def mix(x, K):
    w = np.exp(x[:K]); w /= w.sum()
    rho = np.zeros((9, 9), complex)
    off = K
    for i in range(K):
        va = x[off:off+3] + 1j * x[off+3:off+6]; vb = x[off+6:off+9] + 1j * x[off+9:off+12]; off += 12
        v = np.kron(va / np.linalg.norm(va), vb / np.linalg.norm(vb))
        rho += w[i] * np.outer(v, v.conj())
    return rho

best = {}
for K in [1, 2, 3, 4, 6, 9]:
    bk = 0
    for sgn in [1, -1]:
        for rep in range(25):
            x0 = rng.normal(size=K + 12 * K)
            r = minimize(lambda x: -sgn * dG(mix(x, K), 3), x0, method="BFGS", options={"maxiter": 3000})
            bk = max(bk, abs(dG(mix(r.x, K), 3)))
    best[K] = bk
    log(f"T6: K={K} product terms, complex vectors, max |dG3| found = {bk:.6f}")
# also maximize over arbitrary states (upper reference) to see whether 1/4 is a separable-specific value
def anystate(x):
    X = (x[:81] + 1j * x[81:]).reshape(9, 9); r = X @ X.conj().T; return r / np.trace(r).real
ba = 0
for rep in range(20):
    for sgn in [1, -1]:
        r = minimize(lambda x: -sgn * dG(anystate(x), 3), rng.normal(size=162), method="BFGS", options={"maxiter": 3000})
        ba = max(ba, abs(dG(anystate(r.x), 3)))
log(f"T6: reference, max |dG3| over ALL states = {ba:.6f}")

# ---------- T3: Sigma_1 not a polynomial: kink along a line of states ----------
l3 = np.diag([1, -1, 0.0])
X = np.kron(l3, l3)
for t in [-0.02, -0.01, 0, 0.01, 0.02]:
    rho = (np.eye(9) + t * X) / 9
    s1 = np.linalg.svd(realign(rho), compute_uv=False).sum()
    log(f"T3: t={t:+.3f}  Sigma_1={s1:.10f}  1/3+2|t|/9={1/3+2*abs(t)/9:.10f}  min eig={np.linalg.eigvalsh(rho).min():.3f}")

# ---------- T8: kappa(V) vs degeneracy for chessboard ----------
def kappa(rho, tol=1e-10):
    lam = np.linalg.eigvalsh(rho)[::-1]; lam = lam[lam > tol]
    V = np.array([[l ** k for l in lam] for k in range(1, len(lam) + 1)])
    gap = np.min(np.abs(np.diff(lam))) if len(lam) > 1 else np.nan
    return np.linalg.cond(V), lam, gap

rows = []
import itertools
for p in itertools.product([1, 2, 3, 4], [1, 2, 3], [1, 2, 3, 4], [1, 2, 3], [1, 2, 3], [1, 2, 3]):
    a_, b_, c_, d_, m_, n_ = p
    if m_ * n_ == a_ * b_:
        continue
    k, lam, gap = kappa(chessboard(*p))
    rows.append((k, gap / lam.max(), m_ * n_ / (a_ * b_), len(lam)))
rows = np.array(rows)
big = rows[:, 0] > 1e12
log(f"T8: grid states {len(rows)}; kappa>1e12: {big.sum()}; among them min relative eigengap max={rows[big,1].max():.2e}; "
    f"among kappa<1e6 min relative gap = {rows[~big,1].min():.2e}")
log(f"T8: |mn/ab-1| for kappa>1e12: range {np.abs(rows[big,2]-1).min():.3f}..{np.abs(rows[big,2]-1).max():.3f}")
log(f"T8: Spearman(kappa, rel gap) = {__import__('scipy.stats').stats.spearmanr(rows[:,0], rows[:,1]).correlation:.3f}; "
    f"Spearman(kappa, |mn/ab-1|) = {__import__('scipy.stats').stats.spearmanr(rows[:,0], np.abs(rows[:,2]-1)).correlation:.3f}")
# near boundary: mn/ab = 1+delta
for delta in [1e-1, 1e-3, 1e-5, 1e-7]:
    ks = []
    for _ in range(50):
        a_, b_, c_, d_, m_ = rng.uniform(0.5, 3, size=5)
        n_ = a_ * b_ * (1 + delta) / m_
        ks.append(kappa(chessboard(a_, b_, c_, d_, m_, n_))[0])
    log(f"T8: mn/ab = 1+{delta:g}: median kappa = {np.median(ks):.2e}, max = {np.max(ks):.2e}")
# Tiles: degenerate spectrum, protocol on distinct eigenvalues
k, lam, gap = kappa(T)
log(f"T8: Tiles nonzero eigenvalues {np.round(lam,6)}; naive r x r Vandermonde cond = {k:.2e}")
# degenerate-aware protocol: sum_i p_i = m_1 / (1/4) for Tiles; compare with direct projector
Pr = 4 * T
for _ in range(3):
    v = rand_product(rng)
    m1 = np.real(v.conj() @ T @ v)
    log(f"T8: Tiles probe: 1-4*m1 = {1-4*m1:.6f}, direct <ab|(1-P)|ab> = {1-np.real(v.conj()@Pr@v):.6f}")

open("v1_checks.log", "w").write("\n".join(out) + "\n")
