"""ADDITIONAL TASK: internal connectivity of CCNR detectability numbers and ranks.
The work provides several different numbers for the same size (percentage of the family detected by CCNR,
that is ||R||_1 > 1) for the same size. We compute the truth.
"""
import numpy as np, itertools
from scipy import linalg
from common import chessboard, tiles, horodecki, realign, ranga, ptrans_A, log_do

log = log_do("h_consistency.log")
rng = np.random.default_rng(5)
S1 = lambda r: float(np.sum(linalg.svdvals(realign(r, 3, 3))))

log("### H1. What percentage of each family is detected by CCNR (||R||_1 > 1)?")

# Horodecki a in [0.01,0.99], 2000 pts (as SI l.860)
a = np.linspace(0.01, 0.99, 2000)
h = np.array([S1(horodecki(x)) for x in a])
log(f"  Horodecki (2000 pts, a in [0.01,0.99]): ||R||_1 > 1 for {int((h>1).sum())}/2000 "
    f"= {100*(h>1).mean():.1f}%   (min {h.min():.8f}, max {h.max():.8f})")
log("   NUMBERS IN THE WORK for the same size:")
log("     SI l.798  'detected by the realignment criterion throughout the parameter range' = 100%")
log("     SI l.551  'Channel (C) alone ... 94% of Horodecki'")
log("     SI l.754  Table: 'CCNR (||R||_1>1) Horodecki 28%'")
log("     data/be_dataset_v2_stats.json: Horo ccnr 2000, range 0  ->  100%")

# Tiles + noise
log("")
tt = tiles()
log(f"  Tiles clean: ||R||_1 = {S1(tt):.6f}  -> detected")
for lo, hi, etyk in [(0, 0.15, "SI l.430/457: eps in [0,0.15]"), (0, 0.05, "SI l.862: eps in [0,0.05]")]:
    eps = rng.uniform(lo, hi, 2000)
    v = np.array([S1((1 - e) * tt + e * np.eye(9) / 9) for e in eps])
    log(f"  Tiles+noise {etyk}: ||R||_1>1 for {100*(v>1).mean():.1f}%  (min {v.min():.4f} max {v.max():.4f})")
log("   NUMBERS IN PAPER: 91% (SI l.754), 100% (SI l.551 channel C), 100% (SI l.457)")
log("   data/be_dataset_v2_stats.json: Tiles ccnr 459, range 0, fail 41 -> 459/500 = 91.8%")

# Checkered board: full grid
log("")
ch = []
for p in itertools.product(range(1, 5), repeat=4):
    for m, n in itertools.product(range(1, 4), repeat=2):
        if m * n == p[0] * p[1]:
            continue
        ch.append(S1(chessboard(*p, m, n)))
ch = np.array(ch)
log(f"  Checkered board (full grid, n={len(ch)}): ||R||_1 > 1 for "
    f"{int((ch>1).sum())}/{len(ch)} = {100*(ch>1).mean():.1f}%")
log(f"    min {ch.min():.6f}  max {ch.max():.6f}")
log("   NUMBERS IN THE WORK: 4% (SI l.754), 17.5% (SI l.551 channel C), 0% (implied by")
log("   main l.115/156/276, SI l.396/422/838: 'chessboard states have ||R||_1 < 1')")
log("   data/be_dataset_v2.npz (2000 Chess positions): Sigma_1 max 1.06342, 359/2000 = 18.0% have Sigma_1>1")
log("   data/be_dataset_v2_stats.json: Chess ccnr 359, range 1641, fail 71")

log("")
log("### H2. 'chessboard states have ||R||_1 < 1' - kontrprzyklady")
zle = []
for p in itertools.product(range(1, 5), repeat=4):
    for m, n in itertools.product(range(1, 4), repeat=2):
        if m * n == p[0] * p[1]:
            continue
        r = chessboard(*p, m, n)
        s = S1(r)
        if s > 1:
            zle.append(((*p, m, n), s, ranga(r), float(linalg.eigvalsh(ptrans_A(r, 3, 3)).min())))
zle.sort(key=lambda x: -x[1])
log(f"  number of counterexamples on the full grid: {len(zle)}")
log("  10 strongest (params, ||R||_1, sparsity, lambda_min(rho^TA)):")
for z in zle[:10]:
    log(f"    {z[0]}  ||R||_1={z[1]:.6f}  rzad={z[2]}  lam_min(PT)={z[3]:.2e}  mn/ab={z[0][4]*z[0][5]/(z[0][0]*z[0][1]):.3f}")
log("  Each of them is a checkered state of rank 4, PPT, with mn != ab -")
log("  i.e. satisfies ALL assumptions of the statement from the work.")

log("")
log("### H3. Rank Horodecki as a -> 1 (SI l.798: 'approaching rank 1 as a -> 1')")
for a in [0.9, 0.99, 0.999, 1 - 1e-6, 1 - 1e-9, 1 - 1e-12, 1.0]:
    try:
        r = horodecki(a)
        w = np.sort(linalg.eigvalsh(r))[::-1]
        log(f"  a={a!r:22s}: rank {ranga(r)}  spectrum {np.round(w,8)}")
    except Exception as e:
        log(f"  a={a}: {e}")
log("  => rank remains 7 until a = 1 inclusive; at a=1 the state is (I_8 + ...)/9.")
log("     Statement 'approaching rank 1 as a -> 1' is FALSE.")

log("")
log("### H4. main l.276: 'for all chessboard-seeded states at any t>=0")
log("        (since chessboard states already have Sigma_1 < 1)'")
log("  Test: marginal-noise family with chessboard pattern Sigma_1 > 1.")
p = zle[0][0]
r0 = chessboard(*p)
rA = np.trace(r0.reshape(3, 3, 3, 3), axis1=1, axis2=3)
rB = np.trace(r0.reshape(3, 3, 3, 3), axis1=0, axis2=2)
log(f"  zarodek {p}: Sigma_1(t=0) = {S1(r0):.6f}")
for t in [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]:
    rt = (1 - t) * r0 + t * np.kron(rA, rB)
    log(f"   t={t:<6g}: Sigma_1 = {S1(rt):.6f}  {'(CCNR WYKRYWA)' if S1(rt)>1 else ''}")
log("  => the premise of the statement is false, so the conclusion 'CCNR powerless for all'")
log("     states with chessboard pattern' also does not hold.")
log("=== end ===")
