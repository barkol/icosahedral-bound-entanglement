"""T6: sup |dG3| over REAL separable states: rho = (sigma + sigma*)/2, sigma = mixture of K complex product states."""
import numpy as np
from scipy.optimize import minimize
from v1_lib import *
rng = np.random.default_rng(7)
def mix(x, K):
    w = np.exp(np.clip(x[:K], -30, 30)); w /= w.sum()
    rho = np.zeros((9, 9), complex); off = K
    for i in range(K):
        va = x[off:off+3] + 1j*x[off+3:off+6]; vb = x[off+6:off+9] + 1j*x[off+9:off+12]; off += 12
        v = np.kron(va/np.linalg.norm(va), vb/np.linalg.norm(vb)); rho += w[i]*np.outer(v, v.conj())
    return ((rho + rho.conj())/2).real
out = []
a = np.array([1,1j,0])/np.sqrt(2); v = np.kron(a,a)
print("pure complex product |ab>, a=b=(|0>+i|1>)/sqrt2: dG3 =", dG(np.outer(v,v.conj()),3)); out.append(f"pure complex product dG3 = {dG(np.outer(v,v.conj()),3):.6f}")
for K in [1,2,3,4,6,9]:
    bk = 0; bx=None
    for sgn in [1,-1]:
        for rep in range(30):
            r = minimize(lambda x: -sgn*dG(mix(x,K),3), rng.normal(size=13*K), method="BFGS", options={"maxiter":4000})
            val = abs(dG(mix(r.x,K),3))
            if val > bk: bk, bx = val, r.x
    s = f"real SEP, K={K}: max |dG3| = {bk:.8f}"; print(s); out.append(s)
open("v1_t6_real.log","w").write("\n".join(out)+"\n")
