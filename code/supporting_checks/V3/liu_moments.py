"""V3: Liu et al. (PRL 129, 260501) criterion in Hölder version: ||X||_1 >= M2^{3/2}/M4^{1/2}, X=R(rho-rhoA x rhoB);
detection when lower bound > sqrt((1-trA^2)(1-trB^2)). Threshold t for the marginal-noise family."""
import numpy as np, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from window import *
def liu(r):
    A,B = W.marg(r); s = np.linalg.svd(R(r-np.kron(A,B)), compute_uv=False)
    return (s**2).sum()**1.5/np.sqrt((s**4).sum()) - np.sqrt((1-np.trace(A@A).real)*(1-np.trace(B@B).real))
S,_ = seeds(0); out = {}
for k in ['Tiles','Pyramid','Horo_0.3','Horo_0.5','Horo_0.7']:
    out[k] = prog(liu, S[k])[0]; print(k, round(out[k],4))
json.dump(out, open('liu_moments.json','w'), indent=1)
