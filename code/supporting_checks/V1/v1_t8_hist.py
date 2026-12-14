import numpy as np, itertools
from v1_lib import chessboard
ks=[]
for p in itertools.product([1,2,3,4],[1,2,3],[1,2,3,4],[1,2,3],[1,2,3],[1,2,3]):
    if p[4]*p[5]==p[0]*p[1]: continue
    lam=np.linalg.eigvalsh(chessboard(*p))[::-1]; lam=lam[lam>1e-10]
    V=np.array([[l**k for l in lam] for k in range(1,len(lam)+1)]); ks.append(np.linalg.cond(V))
ks=np.array(ks); nd=ks[ks<1e12]
s=f"non-degenerate {len(nd)}/{len(ks)}: kappa min {nd.min():.2e} median {np.median(nd):.2e} max {nd.max():.2e}; degenerate (kappa>1e12) {np.sum(ks>=1e12)}: min {ks[ks>=1e12].min():.1e}"
print(s); open("v1_t8_hist.log","w").write(s+"\n")
