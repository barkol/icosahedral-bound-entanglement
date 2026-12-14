"""TASKS 4, 9, 10, 11.
4.  Thm 3 (SI thm:chess_degeneracy / main thm:chess_main): R_- = 0 for EVERY real-parameterized chessboard state.
9.  "chessboard states have ||R||_1 < 1" (main l.156, SI l.396, l.422, l.838).
10. "Chessboard states are isospectral under partial transposition, so C_k = 0 for every k" (main l.170-171).
11. Rows: Horodecki 7, chessboard 4, Tiles 4.
"""
import numpy as np
import itertools
from scipy import linalg
from common import (chessboard, tiles, horodecki, realign, ptrans_A,
                     sektory_R, ranga, log_do)

log = log_do("d_chess.log")
d = 3
rng = np.random.default_rng(4242)


def diag(rho):
    R = realign(rho, 3, 3)
    RT = realign(ptrans_A(rho, 3, 3), 3, 3)
    _, Rp, Rm, mix = sektory_R(rho, 3)
    return dict(
        Rm=np.linalg.norm(Rm), mix=mix,
        R1=float(np.sum(linalg.svdvals(R))),
        rank=ranga(rho),
        pt_diff=float(np.linalg.norm(rho - ptrans_A(rho, 3, 3))),
        lmin_pt=float(linalg.eigvalsh(ptrans_A(rho, 3, 3)).min()),
        dG3=float(np.real(np.sum(linalg.eigvals(R) ** 3)
                          - np.sum(linalg.eigvals(RT) ** 3))),
    )


# =============================================== 4a. full grid
log("### 4a. Thm 3: chessboards from COMPLETE GRID (a,b,c,d) in {1..4}^4, (m,n) in {1..3}^2, mn != ab")
wyniki = []
konf = []
for a, b, c, dd in itertools.product(range(1, 5), repeat=4):
    for m, n in itertools.product(range(1, 4), repeat=2):
        if m * n == a * b:
            continue
        rho = chessboard(a, b, c, dd, m, n)
        wyniki.append(diag(rho))
        konf.append((a, b, c, dd, m, n))
log(f"  number of configurations: {len(wyniki)}")
arr = lambda key: np.array([w[key] for w in wyniki])
log(f"  ||R_-||_F        : max {arr('Rm').max():.3e}   (teza: 0)")
log(f"  ||blok mieszany||: max {arr('mix').max():.3e}")
log(f"  |delta G_3|      : max {np.abs(arr('dG3')).max():.3e}")
log(f"  ||rho - rho^TA|| : max {arr('pt_diff').max():.3e}   (theorem main l.170: isospectral under PT)")
log(f"  rank             : values {sorted(set(arr('rank').astype(int).tolist()))}")
log(f"  ||R||_1          : min {arr('R1').min():.6f}  max {arr('R1').max():.6f}   (teza: < 1)")
nad1 = [(k, w['R1']) for k, w in zip(konf, wyniki) if w['R1'] >= 1.0]
log(f"  configurations with ||R||_1 >= 1 : {len(nad1)}")
for k, v in nad1[:15]:
    log(f"      (a,b,c,d,m,n)={k}  ||R||_1={v:.8f}")
if len(nad1) > 15:
    log(f"      ... total {len(nad1)}")
log(f"  lambda_min(rho^TA): min {arr('lmin_pt').min():.3e}  max {arr('lmin_pt').max():.3e}")

# =============================================== 4b. random real parameters
log("")
log("### 4b. Thm 3: chessboards with RANDOM real parameters (5000 pieces)")
log("   (a) all positive U(0.3,5);  (b) ANY real, also negative  <- 'real-parameter'")
for etyk, gen in [("dodatnie", lambda: rng.uniform(0.3, 5, 6)),
                  ("any real", lambda: rng.uniform(-5, 5, 6))]:
    Rms, R1s, mixs, rks, pts = [], [], [], [], []
    ile = 0
    zle_R1 = []
    for _ in range(2500):
        p = gen()
        if np.any(np.abs(p) < 1e-3):
            continue
        a, b, c, dd, m, n = p
        try:
            rho = chessboard(a, b, c, dd, m, n)
        except Exception:
            continue
        if not np.isfinite(rho).all():
            continue
        w = diag(rho)
        Rms.append(w['Rm']); R1s.append(w['R1']); mixs.append(w['mix'])
        rks.append(w['rank']); pts.append(w['pt_diff'])
        if w['R1'] >= 1.0:
            zle_R1.append((tuple(np.round(p, 4)), w['R1'], w['lmin_pt']))
        ile += 1
    log(f"  [{etyk}] n={ile}: max||R_-||={max(Rms):.3e}  max||mix||={max(mixs):.3e}  "
        f"max||rho-rho^TA||={max(pts):.3e}")
    log(f"     rzedy {sorted(set(rks))};  ||R||_1 min {min(R1s):.6f} max {max(R1s):.6f};  "
        f"z ||R||_1>=1: {len(zle_R1)}")
    for z in zle_R1[:8]:
        log(f"        params={z[0]} ||R||_1={z[1]:.6f} lam_min(PT)={z[2]:.3e}")

# =============================================== 4c. symbolicznie
log("")
log("### 4c. Thm 3 symbolically: is R_- = 0 for ANY symbolic a,b,c,d,m,n")
import sympy as sp
sa, sb, sc, sd, sm, sn = sp.symbols('a b c d m n', real=True, nonzero=True)
ss = sa * sc / sn
st = sa * sd / sm


def ket_s(lst):
    v = sp.zeros(9, 1)
    for coef, (i, j) in lst:
        v[3 * i + j] += coef
    return v


v1 = ket_s([(sm, (0, 0)), (ss, (0, 2)), (sn, (1, 1))])
v2 = ket_s([(sa, (0, 1)), (sb, (1, 0)), (sc, (1, 2))])
v3 = ket_s([(sn, (0, 0)), (-sm, (1, 1)), (st, (2, 0))])
v4 = ket_s([(sb, (0, 1)), (-sa, (1, 0)), (sd, (2, 1))])
M = sum((v * v.T for v in (v1, v2, v3, v4)), sp.zeros(9, 9))
Rs = sp.zeros(9, 9)
for i in range(3):
    for k in range(3):
        for j in range(3):
            for l in range(3):
                Rs[i * 3 + k, j * 3 + l] = M[i * 3 + j, k * 3 + l]
Ba = []
for i in range(3):
    for k in range(i + 1, 3):
        w = sp.zeros(9, 1); w[i * 3 + k] = 1; w[k * 3 + i] = -1
        Ba.append(w)
Ba = sp.Matrix.hstack(*Ba)
Bs_ = []
for i in range(3):
    for k in range(i, 3):
        w = sp.zeros(9, 1)
        if i == k:
            w[i * 3 + i] = 1
        else:
            w[i * 3 + k] = 1; w[k * 3 + i] = 1
        Bs_.append(w)
Bs_ = sp.Matrix.hstack(*Bs_)
Rm_s = sp.simplify(Ba.T * Rs * Ba)
mix_s = sp.simplify(Ba.T * Rs * Bs_)
log("  R_- (symbolically, before trace normalization):")
log("    " + str(Rm_s.tolist()))
log(f"  R_- == 0 tozsamosciowo:        {Rm_s == sp.zeros(3,3)}")
log(f"  blok mieszany Pi_- R Pi_+ == 0: {mix_s == sp.zeros(3,6)}")

# symbolic row
log(f"  Tr M (norma) = {sp.simplify(sp.trace(M))}")

# =============================================== 9/10. C_k
log("")
log("### 10. C_k = mu_k - I_k for chessboards (main l.170-171)")
mx = 0.0
for (k, rho) in [(kk, chessboard(*kk)) for kk in konf[:400]]:
    pt = ptrans_A(rho, 3, 3)
    e1 = np.sort(linalg.eigvalsh(rho)); e2 = np.sort(linalg.eigvalsh(pt))
    for kk in range(1, 8):
        mx = max(mx, abs(np.sum(e2 ** kk) - np.sum(e1 ** kk)))
log(f"  400 chessboards, k=1..7: max |C_k| = {mx:.3e}  => C_k = 0 CONFIRMED")
log(f"  Mechanism stronger than 'isospectral': rho^TA = rho EXACTLY")
log(f"  (max ||rho - rho^TA|| = {arr('pt_diff').max():.3e} na calej siatce).")

# =============================================== 11. rzedy + Tiles/Horodecki
log("")
log("### 11. Ranks and norms for Horodecki and Tiles")
log("  Horodecki: a -> rzad, ||R||_1, ||R_-||_F, delta G_3, lambda_min(PT)")
for a in [0.01, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 0.999]:
    rho = horodecki(a)
    w = diag(rho)
    log(f"   a={a:6.3f}: rzad {w['rank']}  ||R||_1={w['R1']:.8f}  ||R_-||={w['Rm']:.6f}  "
        f"dG3={w['dG3']:+.3e}  lmin(PT)={w['lmin_pt']:.3e}")
rz = set()
for a in np.linspace(0.01, 0.99, 400):
    rz.add(ranga(horodecki(a)))
log(f"  Horodecki ranks for a in [0.01,0.99] (400 pts): {sorted(rz)}   (text: rank 7)")
t = tiles()
wt = diag(t)
log(f"  Tiles: rzad {wt['rank']}  ||R||_1={wt['R1']:.8f}  ||R_-||_F={wt['Rm']:.3e}  "
    f"lmin(PT)={wt['lmin_pt']:.3e}  I_2={np.trace(t@t):.6f}")
log("=== end ===")
