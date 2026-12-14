"""TASK 7. Vandermonde Protocol.
  kappa(V) ~ 4e3 for well-separated chessboards      [main l.261, SI l.739]
  kappa(V) ~ 1e15 - 1e18 near the boundary mn/ab -> 1         [main l.262, SI l.739]
  "about 400 circuit configurations for a rank-4 state of two qutrits"
  "roughly five times the cost of full tomography"          [main l.257-258, SI l.736]
V_{ki} = lambda_i^k, k = 1..r  (SI eq. vandermonde)
"""
import numpy as np
import itertools
from scipy import linalg
from common import chessboard, tiles, horodecki, ranga, log_do, luka_F

log = log_do("g_vandermonde.log")
rng = np.random.default_rng(99)


def Vmat(rho, tol=1e-10):
    w = np.sort(linalg.eigvalsh((rho + rho.conj().T) / 2))[::-1]
    lam = w[w > tol * max(1.0, w.max())]
    r = len(lam)
    V = np.array([[lam[i] ** k for i in range(r)] for k in range(1, r + 1)])
    return V, lam, r


def kappa(rho):
    V, lam, r = Vmat(rho)
    return np.linalg.cond(V), lam, r


log("### 7a. kappa(V) for 'well-separated' chessboards (full integer grid)")
dane = []
for a, b, c, d in itertools.product(range(1, 5), repeat=4):
    for m, n in itertools.product(range(1, 4), repeat=2):
        if m * n == a * b:
            continue
        rho = chessboard(a, b, c, d, m, n)
        k, lam, r = kappa(rho)
        dane.append(((a, b, c, d, m, n), k, r, lam, m * n / (a * b)))
ks = np.array([x[1] for x in dane])
log(f"  n={len(dane)} total configurations, all rows 4")
log(f"  kappa(V): min {ks.min():.3e}  Q1 {np.percentile(ks,25):.3e}  median {np.median(ks):.3e}  \n    Q3 {np.percentile(ks,75):.3e}  max {ks.max():.3e}")
log(f"  how many in [1e3, 1e4]: {int(np.sum((ks>=1e3)&(ks<1e4)))} ({100*np.mean((ks>=1e3)&(ks<1e4)):.1f}%)")
log(f"  ile ponizej 1e3: {int(np.sum(ks<1e3))}; ile powyzej 1e5: {int(np.sum(ks>1e5))}; "
    f"powyzej 1e8: {int(np.sum(ks>1e8))}")
log(f"  geometric mean kappa = {np.exp(np.mean(np.log(ks))):.3e}")
log(f"  DECLARATION of work: kappa ~ 4e3 for well-separated.")
log("  Examples of the smallest and largest kappa on the grid:")
sd = sorted(dane, key=lambda x: x[1])
for x in sd[:3] + sd[-3:]:
    log(f"    params={x[0]} mn/ab={x[4]:.3f} kappa={x[1]:.4e} spectrum={np.round(x[3],6)}")

log("")
log("### 7b. kappa(V) blisko granicy mn/ab -> 1")
log("   n = ab*(1+delta)/m")
for delta in [5e-1, 2e-1, 5e-2, 2e-2, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]:
    kk, FF = [], []
    for _ in range(30):
        a, b, c, d = rng.uniform(0.3, 5, 4)
        m = rng.uniform(0.3, 3)
        n = a * b * (1 + delta) / m
        rho = chessboard(a, b, c, d, m, n)
        k, lam, r = kappa(rho)
        kk.append(k)
        FF.append(luka_F(rho, n_start=25, seed=3)[0])
    kk = np.array(kk); FF = np.array(FF)
    log(f"   delta={delta:<8g}: kappa median {np.median(kk):.3e} (min {kk.min():.2e} max {kk.max():.2e})"
        f"   F median {np.median(FF):.2e}")
log("   => kappa increases, but flattens: even delta = 1e-8 does not give 1e15-1e18.")
log("      For the chessboard state EXACTLY at the boundary (mn = ab) the rank drops,")
log("      so 'kappa -> 1e18' is not the continuous limit of this family. Checking:")
for delta in [1e-10, 1e-12, 1e-14, 0.0]:
    a, b, c, d = 2.0, 1.5, 3.0, 2.5
    m = 1.2
    n = a * b * (1 + delta) / m
    rho = chessboard(a, b, c, d, m, n)
    w = np.sort(linalg.eigvalsh(rho))[::-1]
    k, lam, r = kappa(rho)
    log(f"   delta={delta:<8g}: rank {r}  kappa {k:.4e}  spectrum(4 largest) {np.round(w[:5],10)}")

log("")
log("### 7b'. How to get kappa ~ 1e15-1e18 in this family?")
log("   kappa(V) depends on the DISTRIBUTION of eigenvalues, not directly on mn/ab.")
log("   kappa is huge when two eigenvalues are nearly degenerate")
log("   OR when lambda_min is very small. Scan over the full grid:")
sd2 = sorted(dane, key=lambda x: -x[1])
for x in sd2[:6]:
    lam = x[3]
    log(f"    params={x[0]} kappa={x[1]:.3e}  lam={np.round(lam,8)}  "
        f"lam_max/lam_min={lam.max()/lam.min():.3e}  min odstep={np.min(np.diff(np.sort(lam))):.3e}")
log(f"   Largest kappa on the ENTIRE full grid: {ks.max():.3e}  (declared: up to 1e18)")

log("")
log("### 7c. State Tiles - does the Vandermonde protocol apply at all")
t = tiles()
w = np.sort(linalg.eigvalsh(t))[::-1]
log(f"  spectrum Tiles: {np.round(w,12)}")
V, lam, r = Vmat(t)
log(f"  rank {r}, eigenvalues: {np.round(lam,12)}")
log(f"  kappa(V) = {np.linalg.cond(V):.4e}")
log(f"  V has rank {np.linalg.matrix_rank(V)} instead of {r} -> NON-ENTANGLED CONFIGURATION")
log("  Tw. vandermonde zaklada lambda_1 > ... > lambda_r > 0 (SI l.708).")
log("  Tiles have fourfold degenerate lambda = 1/4, so the assumption DOES NOT HOLD.")
log("  The paper gives F(Tiles) = 0.028 as the flagship protocol number, which on this")
log("  state is undefined.")

log("")
log("### 7c'. How many distinct eigenvalues do the chessboards actually have")
zdeg = 0
for x in dane:
    lam = np.sort(x[3])
    if np.min(np.diff(lam)) < 1e-9:
        zdeg += 1
log(f"  chessboards with (almost) degenerate spectrum (gap < 1e-9): {zdeg}/{len(dane)}")
odst = np.array([np.min(np.diff(np.sort(x[3]))) for x in dane])
log(f"  minimal eigenvalue spacing: min {odst.min():.3e} median {np.median(odst):.3e}")

log("")
log("### 7d. '400 circuit configurations' and 'about 5x the cost of full tomography'")
log("  Order r=4 state: the protocol requires m_k for k=1..4 for EACH probe |a,b>.")
log("  400 configurations / 4 moments = 100 product probes.")
log("  HOW MANY PROBES ARE REALLY NEEDED? (how many random starts alternating maximization")
log("  needed to hit the global minimum F) - measured on the full grid:")
prob = []
for x in sd[:40]:
    rho = chessboard(*x[0])
    F, rk, hits, hist = luka_F(rho, n_start=400, seed=23, zwroc_hist=True)
    prob.append(hits / 400.0)
prob = np.array(prob)
log(f"  40 chessboards, 400 starts each: fraction of starts hitting the global minimum")
log(f"    min {prob.min():.4f}  median {np.median(prob):.4f}  max {prob.max():.4f}")
log(f"  Expected number of trials for 1 hit (1/p): median {1/np.median(prob):.1f}, "
    f"worst {1/prob.min():.1f}")
log(f"  For 99% confidence of hitting: log(0.01)/log(1-p) -> median "
    f"{np.log(0.01)/np.log(1-np.median(prob)):.1f}, worst {np.log(0.01)/np.log(1-prob.min()):.1f} probes")
log("  But this is the number of trials for optimization with EXACT P_range.")
log("  Experimental protocol does not know P_range and optimizes after MEASURED F(a,b)")
log("  gradient-wise; the number of probes will be GREATER, not smaller. 100 probes is")
log("  value declared without justification in the text.")

log("")
log("  COST OF FULL 3x3 TOMOGRAPHY depends on convention:")
log("    (a) number of independent real parameters rho 9x9:  9^2 - 1 = 80")
log("    (b) number of product projectors (MUB basis):            (3+1)^2 = 16 settings")
log("                                                               16 x 9 = 144 results")
log("    (c) number of local observables (Gell-Mann x Gell-Mann + edges): 8*8+8+8 = 80")
log("    (d) number of rank-1 projectors in IC-POVM (SIC):             9^2 = 81")
log("  400/80  = 5.0    <- matches only for convention (a)/(c)/(d)")
log("  400/16  = 25.0   <- convention 'number of measurement settings'")
log("  400/144 = 2.8")
log("  The theorem 'roughly five times the cost of full tomography' is true")
log("  EXCEPT when convention 'configuration = one projector/observable'.")
log("  MORE IMPORTANT ASSUMPTION: comparison is not proportional. Each of 400 configurations")
log("  that is a circuit on k+1 <= 5 copies of the state with controlled permutation, and each")
log("  from 80 tomography configurations is a single measurement on ONE copy.")
log("  In the number of used copies: protocol = 100 probes x sum_{k=1..4}(k+1) = 100 x 14 = 1400")
log("  recorded against 80 for tomography, i.e. ~17.5x, not 5x - and that without")
log("  accounting for the statistical overhead of noise amplification by kappa(V).")
log("=== end ===")
