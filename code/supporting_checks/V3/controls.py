"""V3 controls: (1) filtered CCNR on the whole pool of chessboard states at t=0, (2) negative control on separable states,
(3) optimised local filter A x B for Horodecki a=0.5 in the window, (4) the numbers of Liu et al. for Tiles,
(5) equivalence of the filter-CMC criterion (Gittsovich Prop. IV.13) and CCNR in the filter normal form."""
import numpy as np, json, sys, os
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from window import *
out = {}
# (1)
S, nall = seeds(0)
import itertools
det = conv = 0; vals = []; cc = 0
for i,j,kk,l,p,q in itertools.product([1,2,3,4],[1,2,3],[1,2,3,4],[1,2,3],[1,2,3],[1,2,3]):
    if p*q == i*j: continue
    r = W.chess((i,j,kk,l,p,q))
    if np.linalg.eigvalsh(r).min() < -1e-10: continue
    rf, dev = fnf(r)
    if dev < 1e-8:
        conv += 1; v = ccnr(rf); vals.append(v); det += v > 1e-10
        assert np.linalg.eigvalsh(rf).min() > -1e-9 and np.linalg.eigvalsh(W.pt_A(rf)).min() > -1e-9
    cc += ccnr(r) > 1e-10
out['chess_pool'] = dict(n=nall, fnf_zbiezne=conv, fccnr_wykrywa=int(det), ccnr_wykrywa=int(cc), min_fccnr=float(min(vals)), med_fccnr=float(np.median(vals)))
print(out['chess_pool'], flush=True)
# (2) negative control
rng = np.random.default_rng(1)
def los_sep(n):
    r = 0
    for _ in range(n):
        a = rng.normal(size=3)+1j*rng.normal(size=3); b = rng.normal(size=3)+1j*rng.normal(size=3)
        v = np.kron(a/np.linalg.norm(a), b/np.linalg.norm(b)); r = r + rng.random()*np.outer(v, v.conj())
    return r/np.trace(r).real
mx = -9; mxe = -9
for k in range(2000):
    r = los_sep(rng.integers(3, 12))
    try: rf, dev = fnf(r)
    except np.linalg.LinAlgError: dev = 1
    if dev < 1e-8: mx = max(mx, ccnr(rf))
    mxe = max(mxe, erc(r))
out['separowalne_max'] = dict(fccnr=float(mx), erc=float(mxe))
print(out['separowalne_max'], flush=True)
# (5) filter CMC: Sum xi <= d^2-d, ortonormalne generatory (tr G_i G_j = delta)
G = []
for j in range(3):
    for k in range(j+1,3):
        M = np.zeros((3,3),complex); M[j,k]=M[k,j]=1/np.sqrt(2); G.append(M)
        M = np.zeros((3,3),complex); M[j,k]=-1j/np.sqrt(2); M[k,j]=1j/np.sqrt(2); G.append(M)
G.append(np.diag([1,-1,0])/np.sqrt(2)); G.append(np.diag([1,1,-2])/np.sqrt(6))
def filter_cmc(rf):  # rf w FNF: rho = (I + sum c_ij G_i x G_j)/9 -> c = 9 tr(rho G_i x G_j)
    C = np.array([[9*np.trace(rf@np.kron(g,h)).real for h in G] for g in G])
    return np.linalg.svd(C, compute_uv=False).sum() - 6
r0 = W.tiles().real
for t in [0.1, 0.17, 0.18]:
    rf,_ = fnf(mn(r0,t)); print('FNF equiv t',t,'filterCMC/6',filter_cmc(rf)/6,'CCNR*3/2... ccnr',ccnr(rf), 'stosunek', filter_cmc(rf)/9/ccnr(rf) if abs(ccnr(rf))>1e-9 else None)
# (3) optymalizacja filtra
def fccnr_opt(r, nstart=12):
    best = -9
    def f(x):
        A = x[:9].reshape(3,3)+np.eye(3); B = x[9:].reshape(3,3)+np.eye(3); X = np.kron(A,B)
        s = X@r@X.T; tr = np.trace(s).real
        return -(ccnr(s/tr)) if tr > 1e-12 else 9
    r2, _ = fnf(r); x0s = [np.zeros(18)] + [0.3*rng.normal(size=18) for _ in range(nstart)]
    for x0 in x0s:
        res = minimize(f, x0, method='Nelder-Mead', options=dict(maxiter=20000, xatol=1e-10, fatol=1e-13))
        best = max(best, -res.fun)
    # takze start z FNF
    def g(x):
        A = x[:9].reshape(3,3)+np.eye(3); B = x[9:].reshape(3,3)+np.eye(3); X = np.kron(A,B)
        s = X@r2@X.T; return -(ccnr(s/np.trace(s).real))
    res = minimize(g, np.zeros(18), method='Nelder-Mead', options=dict(maxiter=20000, xatol=1e-10, fatol=1e-13))
    return max(best, -res.fun), -g(np.zeros(18))
r0 = np.real(W.horodecki(0.5)); opt = {}
for t in [0.015, 0.018, 0.02, 0.025, 0.03, 0.04]:
    b, fn = fccnr_opt(mn(r0,t)); opt[t] = (float(b), float(fn)); print('Horo0.5 t',t,'opt filtr CCNR-1',b,'FNF',fn, flush=True)
out['horo05_opt_filtr'] = opt
# (4) Liu: Tiles
r0 = W.tiles().real; A,B = W.marg(r0)
X = R(r0-np.kron(A,B)); s = np.linalg.svd(X, compute_uv=False)
M2, M4 = (s**2).sum(), (s**4).sum()
out['liu_tiles'] = dict(trnorm=float(s.sum()), rhs=float(np.sqrt((1-np.trace(A@A))*(1-np.trace(B@B)))), holder=float(M2**1.5/M4**0.5), trA2=float(np.trace(A@A)))
print(out['liu_tiles'])
json.dump(out, open('controls.json','w'), indent=1)
