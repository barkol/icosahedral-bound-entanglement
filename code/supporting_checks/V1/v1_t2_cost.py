"""T2: number of probe evaluations F(a,b) a classical optimiser needs (noiseless), x r moments per probe."""
import numpy as np
from scipy.optimize import minimize
from v1_lib import *
rng=np.random.default_rng(3); log=[]
def prod(th):
    a=np.array([np.cos(th[0]), np.sin(th[0])*np.cos(th[1])*np.exp(1j*th[2]), np.sin(th[0])*np.sin(th[1])*np.exp(1j*th[3])])
    b=np.array([np.cos(th[4]), np.sin(th[4])*np.cos(th[5])*np.exp(1j*th[6]), np.sin(th[4])*np.sin(th[5])*np.exp(1j*th[7])])
    return np.kron(a,b)
for name,rho in [("Tiles",tiles()),("Chess(1,1,2,1,1,3)",chessboard(1,1,2,1,1,3)),("Chess(2,1,3,2,1,3)",chessboard(2,1,3,2,1,3))]:
    w,U=np.linalg.eigh(rho); Pr=U[:,w>1e-10]@U[:,w>1e-10].conj().T; r=(w>1e-10).sum()
    F=lambda th: 1-np.real(prod(th).conj()@Pr@prod(th))
    for meth in ["BFGS","Nelder-Mead","Powell"]:
        nf=[];vals=[]
        for rep in range(20):
            res=minimize(F, rng.uniform(0,2*np.pi,8), method=meth, options={"maxiter":20000,"xatol":1e-8,"fatol":1e-12} if meth=="Nelder-Mead" else {})
            nf.append(res.nfev); vals.append(res.fun)
        vals=np.array(vals); fmin=vals.min()
        s=f"{name} rank {r} {meth}: median nfev {int(np.median(nf))} (x{r} moments = {int(np.median(nf))*r} configs/run); best F {fmin:.3e}; runs within 1e-3 rel of best: {(vals<=fmin*(1+1e-3)+1e-12).sum()}/20"
        print(s); log.append(s)
open("v1_t2_cost.log","w").write("\n".join(log)+"\n")
