# V4/B5: thresholds t for CCNR in FNF and after optimized local filter; Horodecki a=0.3,0.5,0.7 + margin noise.
import numpy as np, json, os
from scipy.linalg import sqrtm, inv
from scipy.optimize import minimize
def horo(a):
    r=np.zeros((9,9)); 
    for i in (0,4,8):
        for j in (0,4,8): r[i,j]=a
    for i in (1,2,3,5,7): r[i,i]=a
    r[6,6]=r[8,8]=(1+a)/2; r[6,8]=r[8,6]=np.sqrt(1-a*a)/2; r[8,8]=(1+a)/2
    r[0,8]=r[8,0]=a; r[4,8]=r[8,4]=a
    return r/np.trace(r)
def pt(r,d=3): return r.reshape(d,d,d,d).transpose(2,1,0,3).reshape(d*d,d*d)
def marg(r,d=3):
    R=r.reshape(d,d,d,d); return np.einsum('ijkj->ik',R),np.einsum('ijil->jl',R)
def realign(r,d=3): return r.reshape(d,d,d,d).transpose(0,2,1,3).reshape(d*d,d*d)
def ccnr(r): return np.linalg.svd(realign(r),compute_uv=False).sum()
def fnf(r,it=500):
    for _ in range(it):
        A,B=marg(r); X=np.kron(inv(sqrtm(A)),inv(sqrtm(B))); r=X@r@X.conj().T; r=r/np.trace(r).real
        A,B=marg(r)
        if max(np.abs(A-np.eye(3)/3).max(),np.abs(B-np.eye(3)/3).max())<1e-13: break
    return r
def mn(r,t): A,B=marg(r); return (1-t)*r+t*np.kron(A,B)
def bisect(f,lo,hi,n=50):
    for _ in range(n):
        m=(lo+hi)/2
        if f(m)>1: lo=m
        else: hi=m
    return lo
rng=np.random.default_rng(11)
def optval(r,nst=12):
    def v(x):
        A=(x[:9]+1j*x[9:18]).reshape(3,3); B=(x[18:27]+1j*x[27:]).reshape(3,3); X=np.kron(A,B)
        s=X@r@X.conj().T; tr=np.trace(s).real
        return 9.0 if tr<1e-12 else -ccnr(s/tr)
    best=ccnr(fnf(r))
    # start with FNF filter and random ones
    for k in range(nst):
        x0=np.r_[np.eye(3).ravel(),np.zeros(9),np.eye(3).ravel(),np.zeros(9)]+(0 if k==0 else 0.3)*rng.normal(size=36)
        o=minimize(v,x0,method='BFGS',options=dict(gtol=1e-12,maxiter=4000))
        best=max(best,-o.fun)
    return best
out={}
for a in (0.3,0.5,0.7):
    r0=horo(a)
    ev=np.linalg.eigvalsh(r0); evp=np.linalg.eigvalsh(pt(r0))
    c0=ccnr(r0)
    t_ccnr=bisect(lambda t:ccnr(mn(r0,t)),0,0.2)
    t_fnf=bisect(lambda t:ccnr(fnf(mn(r0,t))),0,0.2)
    # monotonicity of FNF across t (grid)
    g=[ccnr(fnf(mn(r0,t)))-1 for t in np.linspace(0,0.1,41)]
    sign_changes=int(np.sum(np.diff(np.sign(g))!=0))
    out[a]=dict(rank=int((ev>1e-12).sum()),minPT=float(evp.min()),ccnr0=float(c0-1),t_ccnr=t_ccnr,t_fnf=t_fnf,zmiany_znaku_fnf=sign_changes)
    print(a,out[a],flush=True)
tekst={0.3:0.046,0.5:0.039,0.7:0.029}
for a in (0.3,0.5,0.7):
    r0=horo(a); res={}
    for t in (tekst[a]-0.002,tekst[a]):
        res[t]=float(optval(mn(r0,t))-1)
    out[a]["opt_filtr_||R||-1"]=res
    print(a,"opt filtr:",res,flush=True)
json.dump({str(k):v for k,v in out.items()},open("b5_fnf.json","w"),indent=1,default=str)
