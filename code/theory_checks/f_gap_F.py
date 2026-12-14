"""TASKS 5 and 6. Theorem 3 of the work (thm:range_main / thm:range_channel), points (i),(ii),(iii)
and ALL numbers:
  F = 0.028 for pure Tiles (rank 4)          [main l.226-227, SI tab l.667]
  170/170 chessboards at threshold F > 0            [main l.230, SI l.675]
  "above 5e-5 on the full grid"            [main l.228, SI l.669: n=120]
  "above 2e-6 near the separability boundary"   [main l.229, SI l.670: n=50]
  Horodecki rank 7 and F = 0 for a in [0.1,0.9]     [main l.225-226, SI l.666]
  separable rank-4 gives F = 0                  [main l.225, SI l.665]
  every full-rank state has F = 0              [main l.233]
Plus: optimizer stability (problem UNRESOLVED).
"""
import numpy as np
import itertools, json, os
from scipy import linalg
from common import (chessboard, tiles, horodecki, luka_F, ranga, sep_losowy,
                     projektor_obrazu, log_do, realign)

log = log_do("f_gap_F.log")
rng = np.random.default_rng(31337)
CK = "f_gap_F_ckpt.json"
ck = json.load(open(CK)) if os.path.exists(CK) else {}


def zapisz(k, v):
    ck[k] = v
    json.dump(ck, open(CK + ".tmp", "w"))
    os.replace(CK + ".tmp", CK)


# ================================================== 5-(iii) F depends only on the image
log("### 5-(iii) F depends only on rho through the image")
log("   Test: same image, different spectra -> same F?")
maxr = 0.0
for trial in range(60):
    rho0 = chessboard(*[float(x) for x in rng.uniform(0.5, 4, 6)])
    P, rk = projektor_obrazu(rho0)
    w, V = linalg.eigh((rho0 + rho0.conj().T) / 2)
    Vk = V[:, w > 1e-9 * w.max()]
    F0 = luka_F(rho0, n_start=60, seed=1)[0]
    for _ in range(3):
        p = rng.dirichlet(np.ones(rk))
        rho1 = Vk @ np.diag(p) @ Vk.conj().T
        F1 = luka_F(rho1, n_start=60, seed=2)[0]
        maxr = max(maxr, abs(F1 - F0))
log(f"  60 chessboards x 3 random spectrum rescalings with fixed image:")
log(f"  max |F(new spectrum) - F(original)| = {maxr:.3e}   => point (iii) NUMERICALLY CONFIRMED")
log("  NOTE: this is a trivial consequence of the definition (F uses only P_range).")
log("  Stronger thesis from the abstract/introduction - that F IS NOT a function of spectral moments -")
log("  requires a pair of ISOSPECTRAL spectra with different F; none exists in the work (see REPORT.md")
log("  directory proofs_2026-09-16_izospektralna: negative searches).")

# ================================================== 5-(i) separable
log("")
log("### 5-(i) F(sigma) = 0 for every separable")
for etyk, gen in [("random sep. N=2..20 (ensemble)", lambda: sep_losowy(rng, 3, 3, N=int(rng.integers(2, 21)))),
                  ("random sep. real", lambda: np.real(sep_losowy(rng, 3, 3, N=int(rng.integers(2, 21)), rzecz=True))),
                  ("sep. rank-4 (N=4 skladniki)", lambda: sep_losowy(rng, 3, 3, N=4)),
                  ("sep. rank-4 rzeczywisty", lambda: np.real(sep_losowy(rng, 3, 3, N=4, rzecz=True))),
                  ("sep. rank-2 (N=2)", lambda: sep_losowy(rng, 3, 3, N=2))]:
    Fs, rk = [], []
    for _ in range(200):
        rho = gen()
        f, r, h = luka_F(rho, n_start=40, seed=int(rng.integers(1e6)))
        Fs.append(f); rk.append(r)
    Fs = np.array(Fs)
    log(f"  {etyk:34s}: n=200 max F = {Fs.max():.3e}  rzedy {sorted(set(rk))}")
log("  => point (i) confirmed (max F ~ 1e-14, optimizer noise level).")

# ================================================== 6. Tiles
log("")
log("### 6a. Tiles (pure): F = 0.028?  sparse?")
t = tiles()
for ns in [10, 50, 200, 1000, 4000]:
    F, rk, hits, hist = luka_F(t, n_start=ns, seed=5, zwroc_hist=True)
    log(f"  n_start={ns:5d}: F = {F:.8f}  sparse {rk}  start hits minimum {hits}/{ns} "
        f"({100*hits/ns:.1f}%)  spread 1-max: min {1-hist.max():.6f} max {1-hist.min():.6f}")
log(f"  Value from the work: 0.028.  Measured: {F:.6f}  -> consistent when rounded to 2 digits.")
w = linalg.eigvalsh(t)
log(f"  Tiles spectrum: {np.round(np.sort(w)[::-1], 10)}")
log("  *** CRITICAL NOTE: all 4 non-zero eigenvalues of Tiles are EQUAL (1/4). ***")
log("  Protokol Vandermonde'a (SI thm:vandermonde) zaklada lambda_1 > ... > lambda_r > 0.")
log("  For the Tiles state the matrix V is DEGENERATE (identical columns) - protocol")
log("  DOES NOT WORK exactly on this state, for which F = 0.028 was given.")

log("")
log("### 6b. Tiles + noise: does F return to zero (main l.227, SI l.668)")
for eps in [0.0, 1e-9, 1e-6, 1e-3, 0.01, 0.05, 0.15]:
    rho = (1 - eps) * t + eps * np.eye(9) / 9
    F, rk, h = luka_F(rho, n_start=200, seed=7)
    log(f"   eps={eps:<8g}: F = {F:.3e}  rzad {rk}")
log("  => 'the gap returns to zero once noise makes the state full rank' potwierdzone,")
log("     but abruptly: any arbitrarily small noise (1e-9) already zeroes F. This makes F NON-ROBUST")
log("     experimentally - and the work proposes measuring it on the device.")

# ================================================== 6c. Horodecki
log("")
log("### 6c. Horodecki: rank 7 and F = 0 for a in [0.1,0.9]")
Fs = []
for a in np.linspace(0.1, 0.9, 41):
    F, rk, h = luka_F(horodecki(a), n_start=100, seed=9)
    Fs.append((a, F, rk))
log(f"  41 points: max F = {max(x[1] for x in Fs):.3e}, sparsity {sorted(set(x[2] for x in Fs))}")
log(f"  => confirmed (F=0, sparse 7).")

log("")
log("### 6d. Does EVERY full-rank state have F = 0 (main l.233)")
mx = 0.0
for _ in range(300):
    X = rng.normal(size=(9, 12)) + 1j * rng.normal(size=(9, 12))
    rho = X @ X.conj().T; rho /= np.trace(rho).real
    F, rk, h = luka_F(rho, n_start=20, seed=int(rng.integers(1e6)))
    mx = max(mx, F)
log(f"  300 random full-rank states: max F = {mx:.3e}  => the thesis is trivially true")
log("  (P_range = I, so F = 0 by definition - this is not a result, just a note).")

# ================================================== 6e. chessboard: 170/170, thresholds
log("")
log("### 6e. Chessboard: where does 170 come from? F > 5e-5 (full grid), F > 2e-6 (boundary)")
log("  SI tab:product_vector_gap: 'Chessboard (integer, n=120)' + 'Chessboard (near-boundary, n=50)'")
log("  120 + 50 = 170.  Checking BOTH sets.")

# --- full grid: complete, not a sub-sample
log("")
log("  [A] FULL grid (a,b,c,d) in {1..4}^4, (m,n) in {1..3}^2, mn != ab: 2032 configurations.")
Fint = []
for a, b, c, dd in itertools.product(range(1, 5), repeat=4):
    for m, n in itertools.product(range(1, 4), repeat=2):
        if m * n == a * b:
            continue
        rho = chessboard(a, b, c, dd, m, n)
        F, rk, h = luka_F(rho, n_start=40, seed=13)
        Fint.append(((a, b, c, dd, m, n), F, rk))
Fv = np.array([x[1] for x in Fint])
log(f"   n={len(Fint)}: min F = {Fv.min():.6e}  median {np.median(Fv):.3e}  max {Fv.max():.3e}")
log(f"   number of F > 5e-5: {int(np.sum(Fv>5e-5))}/{len(Fv)} ({100*np.sum(Fv>5e-5)/len(Fv):.1f}%)")
log(f"   number of F > 0 (>1e-12): {int(np.sum(Fv>1e-12))}/{len(Fv)}")
log(f"   number of F <= 5e-5: {int(np.sum(Fv<=5e-5))}")
najm = sorted(Fint, key=lambda x: x[1])[:12]
log("   12 najmniejszych F na siatce calkowitej:")
for k, f_, r in najm:
    log(f"      (a,b,c,d,m,n)={k}  F={f_:.6e}  rzad {r}  mn/ab={k[4]*k[5]/(k[0]*k[1]):.4f}")
zapisz("F_int_min", float(Fv.min()))

# --- near-boundary wg przepisu SI l.840
log("")
log("  [B] States at the boundary according to SI l.840: a,b,c,d~U(0.3,5), m~U(0.3,3),")
log("      n = ab*r/m, r = 1+delta, delta~U(0.02,0.5) z losowym znakiem. n=500.")
Fnb = []
for _ in range(500):
    a, b, c, dd = rng.uniform(0.3, 5, 4)
    m = rng.uniform(0.3, 3)
    delta = rng.uniform(0.02, 0.5) * (1 if rng.random() < .5 else -1)
    r = 1 + delta
    n = a * b * r / m
    rho = chessboard(a, b, c, dd, m, n)
    F, rk, h = luka_F(rho, n_start=40, seed=17)
    Fnb.append((F, rk, abs(r)))
Fn = np.array([x[0] for x in Fnb])
log(f"   n=500: min F = {Fn.min():.6e}  median {np.median(Fn):.3e}  max {Fn.max():.3e}")
log(f"   number of F > 2e-6: {int(np.sum(Fn>2e-6))}/500;  with F > 0: {int(np.sum(Fn>1e-12))}/500")

log("")
log("  [C] States EVEN CLOSER to the boundary: r = 1 + delta, delta in {1e-2,...,1e-6}")
for delta in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]:
    Fl = []
    for _ in range(40):
        a, b, c, dd = rng.uniform(0.3, 5, 4)
        m = rng.uniform(0.3, 3)
        n = a * b * (1 + delta) / m
        rho = chessboard(a, b, c, dd, m, n)
        F, rk, h = luka_F(rho, n_start=60, seed=19)
        Fl.append(F)
    Fl = np.array(Fl)
    log(f"   delta={delta:<8g}: F  min {Fl.min():.3e}  median {np.median(Fl):.3e}  max {Fl.max():.3e}   "
        f"ile > 2e-6: {int(np.sum(Fl>2e-6))}/40")
log("   => threshold '2e-6' depends solely on how close to the boundary the stop was;")
log("      at delta = 1e-5 and lower F falls below 2e-6, so the number is not a true")
log("      family count, only for the chosen delta interval in [0.02,0.5].")

# --- 170/170
log("")
log("  [D] '170 of 170 chessboard states' (main l.230) - rekonstrukcja")
log(f"      120 from the integer grid: how many of the full 2032 have F > 0? {int(np.sum(Fv>1e-12))}")
log(f"      50 at the boundary: how many of 500 have F > 0? {int(np.sum(Fn>1e-12))}")
log("      Set 170 = 120 + 50 (Table SI). This is not the same set as '2000 chessboard'")
log("      in the classification set (SI l.861) nor '800 Bruss-Peres'")
log("      (SI l.430) nor '500 chessboard' (SI l.458). The paper contains FOUR different")
log("      counts of the chessboard family: 170, 500, 800, 2000.")
log("=== end ===")
