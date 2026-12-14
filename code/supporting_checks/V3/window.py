"""V3: independent detection thresholds for marginal-noise window.
Criteria: CCNR, enhanced realignment (Zhang+ PRA 77 060301), CCNR in normal form filter
(Gittsovich+ PRA 78 052319), DPS k=2 (own implementation, noise = rho_A x rho_B).
Checkpoint: results appended to window.json after each grain."""
import sys, os, json, itertools
import numpy as np
sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../classifier_dataset")))
import common as W
TU = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(TU, 'window.json')

def R(r):  # realignment <ij|R|kl> = <ik|rho|jl>
    return r.reshape(3,3,3,3).transpose(0,2,1,3).reshape(9,9)
def tn(M): return np.linalg.svd(M, compute_uv=False).sum()
def msqrt_inv(A):
    w,V = np.linalg.eigh(A); return (V/np.sqrt(w))@V.conj().T
def ccnr(r): return tn(R(r)) - 1
def erc(r):
    A,B = W.marg(r)
    return tn(R(r - np.kron(A,B))) - np.sqrt((1-np.trace(A@A).real)*(1-np.trace(B@B).real))
def fnf(r, it=5000, tol=1e-13):
    r = r.copy()
    for _ in range(it):
        A,B = W.marg(r)
        if max(abs(A-np.eye(3)/3).max(), abs(B-np.eye(3)/3).max()) < tol: break
        X = np.kron(msqrt_inv(A), msqrt_inv(B))
        r = X@r@X.conj().T; r /= np.trace(r).real
    A,B = W.marg(r)
    dev = max(abs(A-np.eye(3)/3).max(), abs(B-np.eye(3)/3).max())
    return r, dev
def fccnr(r):
    rf, dev = fnf(r); return ccnr(rf) if dev < 1e-8 else np.nan
def mn(r0, t):
    A,B = W.marg(r0); return (1-t)*r0 + t*np.kron(A,B)

def prog(f, r0, tmax=0.4, n=401):
    """Largest t on the grid where f > 1e-10, plus bisection refinement; also returns whether monotonic."""
    ts = np.linspace(0, tmax, n); v = np.array([f(mn(r0,t)) for t in ts])
    det = v > 1e-10
    if not det.any(): return 0.0, True, float(v[0])
    k = np.max(np.where(det)[0]); mono = bool(det[:k+1].all())
    if k == n-1: return float(tmax), mono, float(v[0])
    lo, hi = ts[k], ts[k+1]
    for _ in range(40):
        m = (lo+hi)/2
        if f(mn(r0,m)) > 1e-10: lo = m
        else: hi = m
    return float(lo), mono, float(v[0])

def dps_mn(r0, k=2):
    import cvxpy as cp
    kol = []
    for occ in itertools.combinations_with_replacement(range(3), k):
        v = np.zeros(3**k)
        for p in set(itertools.permutations(occ)): v[int(''.join(map(str,p)),3)] = 1
        kol.append(v/np.linalg.norm(v))
    V = np.kron(np.eye(3), np.array(kol).T)
    X = cp.Variable((V.shape[1],)*2, hermitian=True); t = cp.Variable()
    Om = V@X@V.T; dims = [3]*(k+1); red, dd = Om, list(dims)
    for _ in range(k-1):
        red = cp.partial_trace(red, dd, axis=len(dd)-1); dd = dd[:-1]
    A,B = W.marg(r0); PB = np.kron(A,B)
    cons = [X >> 0, t >= 0, t <= 1, red == (1-t)*r0 + t*PB]
    for j in range(1,k+1):
        o = Om
        for ax in range(k+1-j, k+1): o = cp.partial_transpose(o, dims, axis=ax)
        cons.append(o >> 0)
    pr = cp.Problem(cp.Minimize(t), cons); pr.solve(solver='MOSEK')
    assert pr.status == 'optimal', pr.status
    return float(t.value)

def seeds(nchess):
    S = {'Tiles': W.tiles().real, 'Pyramid': W.pyramid()}
    for a in [0.3,0.5,0.7]: S[f'Horo_{a}'] = np.real(W.horodecki(a))
    ch = []
    for i,j,kk,l,p,q in itertools.product([1,2,3,4],[1,2,3],[1,2,3,4],[1,2,3],[1,2,3],[1,2,3]):
        if p*q != i*j:
            r = W.chess((i,j,kk,l,p,q))
            if np.linalg.eigvalsh(r).min() > -1e-10: ch.append(((i,j,kk,l,p,q), r))
    rng = np.random.default_rng(20261001)
    for idx in rng.choice(len(ch), nchess, replace=False):
        S['Chess_'+''.join(map(str,ch[idx][0]))] = ch[idx][1]
    return S, len(ch)

if __name__ == '__main__':
    nchess = int(os.environ.get('NCHESS', 30))
    S, nall = seeds(nchess)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for name, r0 in S.items():
        if name in res: continue
        assert abs(np.trace(r0)-1) < 1e-12 and np.linalg.eigvalsh(r0).min() > -1e-10
        assert np.linalg.eigvalsh(W.pt_A(r0)).min() > -1e-9, name
        d = {}
        for nm, f in [('ccnr', ccnr), ('erc', erc), ('fccnr', fccnr)]:
            tt, mono, v0 = prog(f, r0); d[nm] = tt; d[nm+'_mono'] = mono; d[nm+'_t0'] = v0
        d['dps'] = dps_mn(r0)
        res[name] = d
        print(name, {k: (round(v,4) if isinstance(v,float) else v) for k,v in d.items()}, flush=True)
        tmp = OUT+'.tmp'; json.dump(res, open(tmp,'w'), indent=1); os.replace(tmp, OUT)
    print('chess pool', nall)
