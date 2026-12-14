"""T7: try to construct an explicit isospectral pair: entangled PPT rho (DPS k=2 certificate)
and a separable sigma (explicit product decomposition) with identical spectra of rho, rho^TA,
singular values of R and eigenvalues of R."""
import numpy as np, cvxpy as cp
from scipy.optimize import least_squares
from v1_lib import *
rng = np.random.default_rng(11)
log=[]; P=lambda s:(print(s,flush=True),log.append(s))

def feats(r):
    R = realign(r)
    f = []
    f += list(np.sort(np.linalg.eigvalsh(r)))
    f += list(np.sort(np.linalg.eigvalsh(pt_A(r))))
    f += list(np.sort(np.linalg.svd(R, compute_uv=False)))
    for k in range(1, 10):            # power sums of eigenvalues of R (complex) <=> eigenvalue multiset
        z = np.trace(np.linalg.matrix_power(R, k)); f += [z.real, z.imag]
    return np.array(f)

def dps2_entangled(rho):
    """DPS level 2 (PPT symmetric extension on B B'): returns True if NO extension exists."""
    dA=dB=3
    X = cp.Variable((27,27), hermitian=True)
    cons=[X>>0, cp.trace(X)==1]
    # partial trace over B' equals rho
    def ptr_last(X):
        return sum(X[np.ix_([a*9+b*3+c for a in range(3) for b in range(3)],[a*9+b*3+c for a in range(3) for b in range(3)])] for c in range(3))
    cons.append(ptr_last(X)==rho)
    # symmetry under swap B<->B'
    S=np.zeros((27,27))
    for a in range(3):
        for b in range(3):
            for c in range(3): S[a*9+c*3+b, a*9+b*3+c]=1
    cons.append(S@X@S.T==X)
    # PPT w.r.t. A and w.r.t. B'
    def pt(X, sysidx):
        T = cp.reshape(X,(27,27),order='C')
        return cp.partial_transpose(X,[3,3,3],sysidx)
    cons += [pt(X,0)>>0, pt(X,2)>>0]
    pr=cp.Problem(cp.Minimize(0),cons); pr.solve(solver=cp.MOSEK)
    return pr.status

T = tiles()
rA = np.einsum('ijkj->ik', T.reshape(3,3,3,3)); rB = np.einsum('ijil->jl', T.reshape(3,3,3,3))
for t in [0.15]:
    rho = (1-t)*T + t*np.kron(rA, rB)
    st = dps2_entangled(rho)
    P(f"target Tiles-MN t={t}: min eig PT={np.linalg.eigvalsh(pt_A(rho)).min():.3e}, DPS2 status={st}")
    target = feats(rho)
    K = 15
    def sig(x):
        w = x[:K]**2; w = w/w.sum()
        s = np.zeros((9,9),complex); off=K
        for i in range(K):
            va=x[off:off+3]+1j*x[off+3:off+6]; vb=x[off+6:off+9]+1j*x[off+9:off+12]; off+=12
            v=np.kron(va/np.linalg.norm(va), vb/np.linalg.norm(vb)); s+=w[i]*np.outer(v,v.conj())
        return s
    best=None
    for rep in range(3):
        x0 = rng.normal(size=13*K)
        r = least_squares(lambda x: feats(sig(x))-target, x0, xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=150)
        c = np.abs(feats(sig(r.x))-target).max()
        P(f"  restart {rep}: max |feature mismatch| = {c:.2e}")
        if best is None or c<best[0]: best=(c,r.x)
        if c<1e-10: break
    if best[0] < 1e-9:
        np.savez(f"v1_t7_pair_t{t}.npz", rho=rho, sigma=sig(best[1]), x=best[1])
        P(f"  PAIR FOUND at t={t}: mismatch {best[0]:.2e}; sigma separable by construction (K={K}), rho DPS2 {st}")
        break
open("v1_t7_isospec.log","w").write("\n".join(log)+"\n")
