"""V2c (R4, R5): ||R||_1 on chessboard grids and for Horodecki; duplicates in the Chess family set."""
import os  # needed by the relative paths below
import sys, itertools, numpy as np
sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../theory_checks")))
from common import chessboard, horodecki, realign
def S1(r): return np.linalg.svd(realign(r, 3, 3), compute_uv=False).sum()
def siatka(A, B, C, Dd, M, N):
    return [p for p in itertools.product(A, B, C, Dd, M, N) if p[4] * p[5] != p[0] * p[1]]
g = {"SI {1..4}^4x{1..3}^2": siatka(*[range(1, 5)] * 4, range(1, 4), range(1, 4)),
     "zbior a,c<=4; b,d,m,n<=3": siatka(range(1, 5), range(1, 4), range(1, 5), range(1, 4), range(1, 4), range(1, 4)),
     "{1,2,3}^6": siatka(*[range(1, 4)] * 6),
     "+-{1,2,3}^6": siatka(*[[-3, -2, -1, 1, 2, 3]] * 6)}
for k, G in g.items():
    s = np.array([S1(chessboard(*p)) for p in G])
    print(f"{k}: N={len(G)}, >1: {100*(s > 1 + 1e-9).mean():.2f}%, <1: {100*(s < 1 - 1e-9).mean():.2f}%, max {s.max():.4f}")
a = np.linspace(0.001, 0.999, 999); h = np.array([S1(horodecki(x)) - 1 for x in a])
print(f"Horodecki a in [0.001,0.999]: min(||R||_1-1) = {h.min():.3e} (a={a[h.argmin()]:.3f}), max = {h.max():.4e} (a={a[h.argmax()]:.3f}), all>0: {(h > 0).all()}")
for thr in (1e-4, 1e-3, 2e-3, 3e-3):
    print(f"   frakcja a w [0.01,0.99] z ||R||_1-1 > {thr:g}: {np.mean(h[(a >= 0.01) & (a <= 0.99)] > thr):.3f}")
Z = np.load(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../classifier_dataset/dataset.npz")), allow_pickle=True)
X = Z["X"][Z["fam"].astype(str) == "Chess"]
u = np.unique(np.round(X, 10), axis=0)
print(f"Chess set: {len(X)} rows, unique feature vectors {len(u)}; ||R||_1>1: {100*(X[:,0] > 1+1e-9).mean():.1f}% (rows), {100*(u[:,0] > 1+1e-9).mean():.1f}% (unique)")
