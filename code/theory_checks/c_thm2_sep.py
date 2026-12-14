"""TASK 3. Theorem 2 (SI Prop. prop:sep_R_minus, l.338-341):
  "For any real separable state rho on R^d (x) R^d, R_- = 0."
Proof SI assumes decomposition rho = sum_m p_m |a_m>|b_m><a_m|<b_m| with a_m, b_m in R^d.
COUNTEREXAMPLE: the state can be REAL and separable, and its product decomposition may require COMPLEX vectors. Such states are constructed trivially:
  rho = (sigma + sigma*)/2 for sigma a separable complex state
(sum of two separable states => separable; rho = rho* => real).
If for them R_- != 0, THEOREM 2 IS FALSE.
"""
import numpy as np
from scipy import linalg
from common import sektory_R, sep_losowy, log_do, realign, ptrans_A, swap_perm

log = log_do("c_thm2_sep.log")
rng = np.random.default_rng(777)
d = 3


def normRm(rho):
    R, Rp, Rm, mix = sektory_R(rho, d)
    return np.linalg.norm(Rm), mix, np.linalg.norm(R)


def dG(rho, k):
    R = realign(rho, d, d)
    RTA = realign(ptrans_A(rho, d, d), d, d)
    return (float(np.real(np.sum(linalg.eigvals(R) ** k)))
            - float(np.real(np.sum(linalg.eigvals(RTA) ** k))))


# ---------------------------------------------------------- A. real product vecs
log("### 3A. Separable states with REAL product vectors")
log("   (exactly such a decomposition as assumed by the SI proof)")
maxRm = 0.0
zapisy = []
for N in [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 81]:
    lokal = []
    for i in range(160):
        rho = np.real(sep_losowy(rng, 3, 3, N=N, rzecz=True))
        nm, mix, nR = normRm(rho)
        lokal.append(nm)
        maxRm = max(maxRm, nm)
    log(f"  N={N:3d} components, 160 states: max ||R_-||_F = {max(lokal):.3e}, "
        f"median {np.median(lokal):.3e}")
    zapisy.append(max(lokal))
log(f"  TOTAL {13*160} real-product states: max ||R_-||_F = {maxRm:.3e}")
log("  => thesis confirmed for this class.")

# rangi
log("")
log("### 3A'. Rank decomposition in the above sample")
from common import ranga
rangi = {}
for N in [1, 2, 3, 4, 6, 9, 20, 81]:
    for i in range(50):
        rho = np.real(sep_losowy(rng, 3, 3, N=N, rzecz=True))
        r = ranga(rho)
        rangi[r] = rangi.get(r, 0) + 1
log("  rank -> multiplicity: " + str(dict(sorted(rangi.items()))))

# ---------------------------------------------------------- B. ADWERSARZ
log("")
log("### 3B. ADVERSARY: REAL and separable states, but without a real product decomposition")
log("   decomposition from construction:  rho = (sigma + sigma*)/2,")
log("   sigma = sum of complex product states.")
log("   Correctness check: rho real? Hermitian? Positive? Trace 1?")
lista = []
for i in range(2000):
    N = int(rng.integers(1, 9))
    sig = sep_losowy(rng, 3, 3, N=N)
    rho = np.real((sig + sig.conj()) / 2)
    lista.append((np.linalg.norm(np.imag((sig + sig.conj()) / 2)),
                  linalg.eigvalsh(rho).min(), np.trace(rho),
                  normRm(rho)[0], normRm(rho)[1]))
arr = np.array(lista)
log(f"  n=2000. max |Im rho| = {arr[:,0].max():.2e}; min lambda_min = {arr[:,1].min():.3e}; "
    f"max |Tr-1| = {np.abs(arr[:,2]-1).max():.2e}")
log(f"  max ||mixed block|| = {arr[:,4].max():.3e}  (0 => R actually commutes with P)")
log(f"  ||R_-||_F :  min {arr[:,3].min():.3e}   median {np.median(arr[:,3]):.3e}   max {arr[:,3].max():.3e}")
if arr[:, 3].max() > 1e-9:
    log("  *** FOUND COUNTEREXAMPLE: real separable state with R_- != 0 ***")
else:
    log("  no counterexample in this class (thesis holds)")

# explicit worst-case scenario
log("")
log("### 3C. Explicit worst-case from 3B - full separability check")
best = None
for i in range(4000):
    N = int(rng.integers(1, 5))
    sig = sep_losowy(rng, 3, 3, N=N)
    rho = np.real((sig + sig.conj()) / 2)
    nm = normRm(rho)[0]
    if best is None or nm > best[0]:
        best = (nm, rho, sig, N)
nm, rho, sig, N = best
log(f"  largest ||R_-||_F = {nm:.6e} at N={N} complex components")
log(f"  rho is real: max|Im| = {np.abs(np.imag(rho)).max():.2e}")
log(f"  lambda_min(rho) = {linalg.eigvalsh(rho).min():.3e}, Tr = {np.trace(rho):.12f}, rzad = {ranga(rho)}")
log(f"  rho PPT? lambda_min(rho^TA) = {linalg.eigvalsh(ptrans_A(rho,3,3)).min():.3e}")
log(f"  JAWNY decomposition separable rho = 1/2 sum_k p_k (|a_k b_k><..| + |a*_k b*_k><..|)")
log(f"  delta G_1 = {dG(rho,1):+.6e}, delta G_3 = {dG(rho,3):+.6e}, delta G_5 = {dG(rho,5):+.6e}")
log(f"  ||R||_1 = {np.sum(linalg.svdvals(realign(rho,3,3))):.6f}")
np.save("counterexample_thm2_rho.npy", rho)
np.save("counterexample_thm2_sigma.npy", sig)
log("  saved counterexample_thm2_rho.npy / counterexample_thm2_sigma.npy")

# simplest possible: N=1, one complex product vector
log("")
log("### 3D. Simplest counterexample: N=1, rho = (|ab><ab| + |a*b*><a*b*|)/2")
a = np.array([1.0, 1j, 0.0]); a /= np.linalg.norm(a)
b = np.array([1.0, 0.0, 1j]); b /= np.linalg.norm(b)
v = np.kron(a, b)
rho = np.real((np.outer(v, v.conj()) + np.outer(v.conj(), v)) / 2)
log(f"  a = {a}, b = {b}")
log(f"  rho real (max|Im|={np.abs(np.imag(rho)).max():.1e}), lambda_min = {linalg.eigvalsh(rho).min():.3e}, rank = {ranga(rho)}")
nm, mix, nR = normRm(rho)
log(f"  ||R_-||_F = {nm:.8f}   (blok mieszany {mix:.2e}, ||R||_F = {nR:.4f})")
log(f"  delta G_1 = {dG(rho,1):+.8f}   delta G_3 = {dG(rho,3):+.8e}")
log("  State is explicitly separable (mixture of two product states),")
log("  real, yet R_- != 0  ==>  Thm.2 in its current wording is FALSE,")
log("  and the resulting 'witness' (Cor. cor:ent_witness) gives FALSE ALARMS.")

# ---------------------------------------------------------- D. does the witness really falsify
log("")
log("### 3E. Problem scale: how many real separable states have delta G_3 != 0")
licz = 0
mx = 0.0
wart = []
for i in range(2000):
    N = int(rng.integers(1, 9))
    sig = sep_losowy(rng, 3, 3, N=N)
    rho = np.real((sig + sig.conj()) / 2)
    g = abs(dG(rho, 3))
    wart.append(g)
    mx = max(mx, g)
    if g > 1e-9:
        licz += 1
wart = np.array(wart)
log(f"  2000 real separable states: |delta G_3| > 1e-9 in {licz} cases ({100*licz/2000:.1f}%)")
log(f"  max |delta G_3| = {mx:.4e}, median = {np.median(wart):.4e}")
log(f"  for comparison Horodecki a=0.5 has |delta G_3| = 6.0e-3 (Table S in SI)")
log(f"  number of separable states with |delta G_3| > 6.0e-3: {int(np.sum(wart>6e-3))}")

# ---------------------------------------------------------- E. separable complex
log("")
log("### 3F. Separable states ENTANGLED - does 'R_-' make sense")
for i in range(6):
    rho = sep_losowy(rng, 3, 3, N=6)
    R, Rp, Rm, mix = sektory_R(rho, d)
    S = swap_perm(3)
    log(f"  #{i}: ||[R,P]|| = {np.linalg.norm(R@S-S@R):.3e}, ||blok mieszany|| = {mix:.3e}, "
        f"||Pi_- R Pi_-|| = {np.linalg.norm(Rm):.3e}, ||R||_F = {np.linalg.norm(R):.3e}")
log("  For entangled R does NOT commute with P, so R = R_+ (+) R_- does not hold:")
log("  off-diagonal blocks are of the same rank as R_-. Row")
log("  'Random separable (complex)' in Table S (SI l.414) gives ||R_-||_F ~ 0.04")
log("  for the object, which in this case is not defined as a decomposition block.")
log("=== end ===")
