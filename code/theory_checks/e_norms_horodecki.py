"""TASK 8. Three different numbers in one work for the same quantity:
  main.tex l.115 : "Horodecki states satisfy ||R||_1 > 1 (marginally, ||R||_1 - 1 < 0.004)"
  main.tex l.278 : "Since the Horodecki family barely satisfies Sigma_1 > 1 (Sigma_1 - 1 < 0.003)"
  main.tex l.299 : "barely resolves Horodecki states, with ||R||_1 - 1 < 0.004"
Which is correct? We compute max_{a in [0.01,0.99]} (||R||_1 - 1) with high precision.
"""
import numpy as np
from scipy import linalg, optimize
from common import horodecki, realign, log_do

log = log_do("e_norms_horodecki.log")


def f(a):
    return float(np.sum(linalg.svdvals(realign(horodecki(a), 3, 3)))) - 1.0


log("### 8. max_a (||R(rho_Hor(a))||_1 - 1)")
aa = np.linspace(0.01, 0.99, 20001)
vals = np.array([f(x) for x in aa])
i = int(np.argmax(vals))
log(f"  grid 20001 pts on [0.01,0.99]: max = {vals[i]:.10e} at a = {aa[i]:.6f}")
res = optimize.minimize_scalar(lambda x: -f(x), bracket=(aa[max(i-1,0)], aa[i], aa[min(i+1,len(aa)-1)]),
                               method="brent", options=dict(xtol=1e-12))
log(f"  Brent: max = {-res.fun:.12e} at a = {res.x:.10f}")
log(f"  min on grid = {vals.min():.6e} at a = {aa[int(np.argmin(vals))]:.4f}")
log(f"  is ||R||_1 > 1 for every a in [0.01,0.99]?  min(||R||_1 - 1) = {vals.min():.3e} -> "
    f"{'YES' if vals.min() > 0 else 'NO'}")

M = -res.fun
log("")
log(f"  PRAWDZIWE MAKSIMUM: ||R||_1 - 1 = {M:.8f}  (a = {res.x:.6f})")
log(f"  main l.115 '< 0.004' : {'PRAWDA' if M < 0.004 else 'FALSZ'}")
log(f"  main l.278 '< 0.003' : {'PRAWDA' if M < 0.003 else 'FALSZ'}  (margines {0.003-M:.2e})")
log(f"  main l.299 '< 0.004' : {'PRAWDA' if M < 0.004 else 'FALSZ'}")
log("  All three are formally true, but 0.003 is just above the violation threshold;")
log("  the work reports TWO different limit values for the same quantity.")

# extended range - does the 0.003 limit hold outside [0.01,0.99]?
log("")
log("### 8b. Is the 0.003 bound stable outside the declared range of a")
for lo, hi in [(1e-4, 0.999999), (1e-6, 1 - 1e-9)]:
    ab = np.concatenate([np.geomspace(lo, 0.5, 4000), 1 - np.geomspace(1e-9, 0.5, 4000)])
    ab = ab[(ab > 0) & (ab < 1)]
    v = np.array([f(x) for x in ab])
    log(f"  a in [{lo:g},{hi:g}]: max = {v.max():.8e} at a = {ab[int(np.argmax(v))]:.8f}; "
        f"min = {v.min():.3e}")

# sup above threshold at a
log("")
log("### 8c. Profil ||R||_1 - 1 (co 0.05)")
for a in np.arange(0.05, 1.0, 0.05):
    log(f"   a={a:.2f}: {f(a):.8e}")
log("=== end ===")
