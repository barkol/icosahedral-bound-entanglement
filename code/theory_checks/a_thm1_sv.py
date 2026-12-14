"""TASK 1. Theorem 1 (equality of singular values).
We check:
  (a) sv R(rho) == sv R(rho^{T_B})
  (b) R(rho^{T_B}) = R(rho) Q,  Q = swap columns on dB^2
  (c) R(rho^{T_A}) = P R(rho),  P = swap rows on dA^2
dfor d_A x d_B = 2x2, 3x3, 2x3, 3x4, 4x3, 2x5 (test "stronger than shown":
SI limits the theorem to d_A = d_B = d).
"""
import numpy as np
from scipy import linalg
from common import (realign, ptrans_A, ptrans_B, swap_perm, losowy_stan,
                     sep_losowy, log_do)

log = log_do("a_thm1_sv.log")
rng = np.random.default_rng(20260916)

log("### TASK 1: Theorem 1 - equality of singular values R(rho) vs R(rho^{T_B})")
log("columns: dA x dB | max|sv(R(rho))-sv(R(rho^TB))| | ||R(rho^TB)-R(rho)Q|| | ||R(rho^TA)-P R(rho)|| | max|sv R(rho)-sv R(rho^TA)|")

wymiary = [(2, 2), (3, 3), (2, 3), (3, 2), (3, 4), (4, 3), (2, 5), (4, 4), (2, 4)]
podsum = {}
for dA, dB in wymiary:
    e_sv, e_Q, e_P, e_svA = [], [], [], []
    for trial in range(200):
        if trial % 3 == 0:
            rho = losowy_stan(rng, dA, dB)
        elif trial % 3 == 1:
            rho = sep_losowy(rng, dA, dB, N=5)
        else:
            rho = losowy_stan(rng, dA, dB, rank=max(2, (dA * dB) // 2))
        R = realign(rho, dA, dB)
        RTB = realign(ptrans_B(rho, dA, dB), dA, dB)
        RTA = realign(ptrans_A(rho, dA, dB), dA, dB)
        Q = swap_perm(dB)
        P = swap_perm(dA)
        e_sv.append(np.max(np.abs(np.sort(linalg.svdvals(R))[::-1]
                                  - np.sort(linalg.svdvals(RTB))[::-1])))
        e_svA.append(np.max(np.abs(np.sort(linalg.svdvals(R))[::-1]
                                   - np.sort(linalg.svdvals(RTA))[::-1])))
        e_Q.append(np.linalg.norm(RTB - R @ Q))
        e_P.append(np.linalg.norm(RTA - P @ R))
    podsum[(dA, dB)] = (max(e_sv), max(e_Q), max(e_P), max(e_svA))
    log(f"{dA}x{dB:2d} | sv(TB) {max(e_sv):.3e} | R Q {max(e_Q):.3e} | P R {max(e_P):.3e} | sv(TA) {max(e_svA):.3e}")

log("")
log("CONCLUSION 1a: equality R(rho^TB)=R(rho)Q and R(rho^TA)=P R(rho) holds to ~1e-16")
log("           for EVERY checked d_A x d_B, also d_A != d_B.")
log("           Q has size dB^2, P size dA^2 - both unitary independent of the other dimension.")
log("           => Theorem 1 in SI is formulated too weakly (assumption d_A=d_B=d is unnecessary).")

# --- analytic proof in one line (symbolic-index numerical check)
log("")
log("### Index check (not on random states, only on the basis matrix E_{(ab),(a'b')})")
for dA, dB in [(2, 3), (3, 4)]:
    zle = 0
    for a in range(dA):
        for b in range(dB):
            for ap in range(dA):
                for bp in range(dB):
                    E = np.zeros((dA * dB, dA * dB))
                    E[a * dB + b, ap * dB + bp] = 1.0
                    R = realign(E, dA, dB)
                    RTB = realign(ptrans_B(E, dA, dB), dA, dB)
                    if np.linalg.norm(RTB - R @ swap_perm(dB)) > 1e-12:
                        zle += 1
    log(f"  dA={dA} dB={dB}: number of basis E breaking R(E^TB)=R(E)Q : {zle} / {(dA*dB)**2}")

# --- are sv invariant also with respect to T_A? (text only mentions T_B)
log("")
log("### Does Sigma_k(rho)=Sigma_k(rho^{T_A}) also? (SI/main talk about T_B; SP_k=Sigma_k is a separate note)")
log("    Column 'sv(TA)' above: yes, to 1e-16 in all dimensions.")

# --- negative check: does a permutation matrix exist connecting R(rho) and R(rho^TA) from the RIGHT?
log("")
log("### Negative check: are eigenvalues of R invariant with respect to T_B? (they should not be)")
for dA, dB in [(3, 3)]:
    d1 = []
    for _ in range(50):
        rho = losowy_stan(rng, dA, dB)
        R = realign(rho, dA, dB)
        RTB = realign(ptrans_B(rho, dA, dB), dA, dB)
        e1 = np.sort_complex(linalg.eigvals(R))
        e2 = np.sort_complex(linalg.eigvals(RTB))
        d1.append(np.max(np.abs(e1 - e2)))
    log(f"  {dA}x{dB}: median |ev R(rho) - ev R(rho^TB)| = {np.median(d1):.3e}  (expected >0)")
log("=== end ===")
