"""V3: CCNR after OPTIMALIZED local filter A x B (not just FNF). The filter preserves separability,
thus ||R(X rho X^+/N)||_1 > 1 is a witness of entanglement. Threshold t (bisection), negative control, checkpoint."""
import numpy as np, json, os, sys
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from window import *
OUT = 'opt_filter.json'
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
def save(): json.dump(res, open(OUT+'.tmp','w'), indent=1); os.replace(OUT+'.tmp', OUT)
rng = np.random.default_rng(7)
def val(x, r):
    A = x[:9].reshape(3,3); B = x[9:].reshape(3,3); X = np.kron(A,B)
    s = X@r@X.conj().T; tr = np.trace(s).real
    if tr < 1e-10: return 9.0
    return -ccnr(s/tr)
def best(r, nstart=8):
    try: r2, dev = fnf(r); 
    except np.linalg.LinAlgError: dev = 1
    starts = [np.r_[np.eye(3).ravel(), np.eye(3).ravel()]]
    if dev < 1e-6:  # start with FNF filter (reconstructed as product of successive steps -> use r2 directly impossible; approximate)
        pass
    starts += [np.r_[(np.eye(3)+0.4*rng.normal(size=(3,3))).ravel(), (np.eye(3)+0.4*rng.normal(size=(3,3))).ravel()] for _ in range(nstart)]
    b = -9; xb = None
    for x0 in starts:
        o = minimize(val, x0, args=(r,), method='Nelder-Mead', options=dict(maxiter=30000, maxfev=30000, xatol=1e-11, fatol=1e-14))
        o = minimize(val, o.x, args=(r,), method='BFGS')
        if -o.fun > b: b, xb = -o.fun, o.x
    fn = ccnr(r2) if dev < 1e-6 else -9
    return max(b, fn), xb
if 'kontrola_ujemna' not in res:
    mx = -9
    for k in range(40):
        n = rng.integers(3, 10); r = 0
        for _ in range(n):
            a = rng.normal(size=3); b = rng.normal(size=3)  # real, as working states
            v = np.kron(a/np.linalg.norm(a), b/np.linalg.norm(b)); r = r + rng.random()*np.outer(v,v)
        r = r/np.trace(r)
        mx = max(mx, best(r, 4)[0])
    res['kontrola_ujemna'] = float(mx); save(); print('negative control max', mx, flush=True)
S, _ = seeds(0)
S = {k: S[k] for k in ['Horo_0.3','Horo_0.5','Horo_0.7','Tiles','Pyramid']}
d = json.load(open('window.json'))
for name, r0 in S.items():
    if name in res: continue
    lo, hi = d[name]['fccnr'], d[name]['dps']
    v, x = best(mn(r0, hi))
    if v > 1e-9:
        res[name] = dict(t_opt='>=dps', dps=hi, v_at_dps=float(v)); save(); print(name, res[name], flush=True); continue
    for _ in range(12):
        m = (lo+hi)/2; v, x = best(mn(r0, m))
        if v > 1e-7: lo = m; xl = x
        else: hi = m
    # verification witness in lo
    A = xl[:9].reshape(3,3); B = xl[9:].reshape(3,3); X = np.kron(A,B); s = X@mn(r0,lo)@X.T; s /= np.trace(s)
    res[name] = dict(t_opt_lo=float(lo), t_opt_hi=float(hi), fnf=d[name]['fccnr'], dps=d[name]['dps'],
                     ccnr_filtr_lo=float(ccnr(s)), minEig=float(np.linalg.eigvalsh(s).min()), minEigPT=float(np.linalg.eigvalsh(W.pt_A(s)).min()),
                     condA=float(np.linalg.cond(A)), condB=float(np.linalg.cond(B)), A=A.tolist(), B=B.tolist())
    save(); print(name, {k: v for k, v in res[name].items() if k not in ('A','B')}, flush=True)
