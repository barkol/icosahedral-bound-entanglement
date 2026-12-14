r"""TASK 2. Decomposition R = R_+ (+) R_- for real settings and
   delta G_k = -2 Tr R_-^k for odd k, delta G_{2m} = 0.
SI: Corollary cor:odd_k (line 315):  \delta G_k = -2 Tr[R_-^k]
    Corollary cor:even_k (line 295):  \delta G_{2m} = 0
    main.tex line 137: "$\delta G_k = -2\,\mathrm{Tr}[R_-^k]$ for odd $k$"
Definition of delta G_k (main l.121, SI l.293): delta G_k = G_k(rho) - G_k(rho^{T_A}).
Proof SI l.306 gives: delta G_k = (1-(-1)^k) Tr[R_-^k]  ==> for odd k +2, not -2.
We check SIGN numerically.
"""
import numpy as np
from scipy import linalg
from common import (realign, ptrans_A, sektory_R, sep_losowy, chessboard,
                     horodecki, tiles, losowy_stan, log_do, swap_perm)

log = log_do("b_sectors.log")
rng = np.random.default_rng(11)
d = 3


def dG(rho, k):
    R = realign(rho, d, d)
    RTA = realign(ptrans_A(rho, d, d), d, d)
    return (float(np.real(np.sum(linalg.eigvals(R) ** k)))
            - float(np.real(np.sum(linalg.eigvals(RTA) ** k))))


def trRm(rho, k):
    R, Rp, Rm, mix = sektory_R(rho, d)
    return float(np.real(np.trace(np.linalg.matrix_power(Rm, k)))), mix


log("### TASK 2a: does for a real state R commute with P and does the mixed block vanish")
log("state | ||[R,P]|| | ||mixed block|| | ||R_-||_F")
przypadki = []
for i in range(6):
    przypadki.append((f"sep rzecz. #{i}", np.real(sep_losowy(rng, 3, 3, N=6, rzecz=True))))
for i in range(4):
    X = rng.normal(size=(9, 9))
    M = X @ X.T
    przypadki.append((f"random real. full.rank #{i}", M / np.trace(M)))
przypadki.append(("chess(1,1,2,1,1,3)", chessboard(1, 1, 2, 1, 1, 3)))
przypadki.append(("Horodecki a=0.5", horodecki(0.5)))
przypadki.append(("Tiles", tiles()))
for i in range(3):
    przypadki.append((f"sep ZESPOLONY #{i}", sep_losowy(rng, 3, 3, N=6)))

S = swap_perm(3)
for nz, rho in przypadki:
    R, Rp, Rm, mix = sektory_R(rho, d)
    kom = np.linalg.norm(R @ S - S @ R)
    log(f"{nz:28s} | [R,P] {kom:.3e} | mix {mix:.3e} | ||R_-||_F {np.linalg.norm(Rm):.6e}")

log("")
log("### TASK 2b: coefficient and sign in delta G_k = c_k * Tr[R_-^k]")
log("state | k | delta G_k | Tr R_-^k | ratio delta G_k / Tr R_-^k")
rzeczywiste = [("sep rzecz.", np.real(sep_losowy(rng, 3, 3, N=6, rzecz=True))),
               ("Horodecki a=0.5", horodecki(0.5)),
               ("Horodecki a=0.3", horodecki(0.3)),
               ("chess(1,1,2,1,1,3)", chessboard(1, 1, 2, 1, 1, 3))]
# real state with large R_-: random real state (not separable)
for i in range(3):
    X = rng.normal(size=(9, 5))
    M = X @ X.T
    rzeczywiste.append((f"random real rzad5 #{i}", M / np.trace(M)))

ilorazy = {}
for nz, rho in rzeczywiste:
    for k in [1, 2, 3, 4, 5, 6, 7]:
        g = dG(rho, k)
        t, mix = trRm(rho, k)
        il = g / t if abs(t) > 1e-12 else float("nan")
        if abs(t) > 1e-9:
            ilorazy.setdefault(k, []).append(il)
        log(f"{nz:26s} | k={k} | dG {g:+.8e} | TrR-^k {t:+.8e} | iloraz {il:+.6f}")
    log("")

log("### Summary of ratios delta G_k / Tr[R_-^k] (only when |Tr R_-^k| > 1e-9)")
for k in sorted(ilorazy):
    arr = np.array(ilorazy[k])
    log(f"  k={k}: n={len(arr)}  min {arr.min():+.6f}  max {arr.max():+.6f}  "
        f"(SI claims -2 for odd k, 0 for even; algebra SI gives 1-(-1)^k)")

log("")
log("### TASK 2c: does the identity hold for G_k = Re Tr[R^k] (and not Tr[R^k])?")
log("For real states R is real, so Tr[R^k] is real")
log("and Re changes nothing. Check: max |Im Tr R^k| after real states:")
mx = 0.0
for nz, rho in rzeczywiste:
    R = realign(rho, 3, 3)
    for k in range(1, 8):
        mx = max(mx, abs(np.imag(np.sum(linalg.eigvals(R) ** k))))
log(f"  max |Im Tr R^k| = {mx:.3e}")
log("For entangled R states R does not commute with P, R_- is not defined,")
log("and delta G_k computed from Re Tr is non-zero also for even k:")
for i in range(3):
    rho = sep_losowy(rng, 3, 3, N=6)
    log(f"  sep zesp #{i}: dG2={dG(rho,2):+.3e} dG3={dG(rho,3):+.3e} dG4={dG(rho,4):+.3e}")

log("")
log("### TASK 2d: is delta G_{2m}=0 for ALL real settings (also entangled NPT)")
zle = 0
mxp = 0.0
for i in range(500):
    X = rng.normal(size=(9, rng.integers(1, 10)))
    M = X @ X.T
    rho = M / np.trace(M)
    for k in [2, 4, 6]:
        mxp = max(mxp, abs(dG(rho, k)))
        if abs(dG(rho, k)) > 1e-9:
            zle += 1
log(f"  500 random real states (rarity 1..9), k=2,4,6: max |delta G_k| = {mxp:.3e}, violations {zle}")
log("=== end ===")
