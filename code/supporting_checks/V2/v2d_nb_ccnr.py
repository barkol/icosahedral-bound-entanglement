"""V2d (R5): ||R||_1 > 1 on near-boundary (SI prescription) and lower bound estimate of CCNR for the chessboard set in table S8."""
import os  # needed by the relative paths below
import sys, numpy as np
sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../theory_checks")))
from common import chessboard, realign
S1 = lambda r: np.linalg.svd(realign(r, 3, 3), compute_uv=False).sum()
rng = np.random.default_rng(5); s = []
for _ in range(2000):
    a, b, c, d = rng.uniform(0.3, 5, 4); m = rng.uniform(0.3, 3); dl = rng.uniform(0.02, 0.5) * rng.choice([-1, 1])
    s.append(S1(chessboard(a, b, c, d, m, a * b * (1 + dl) / m)))
s = np.array(s); print(f"near-boundary: ||R||_1>1 w {100*(s>1).mean():.1f}%, max {s.max():.4f}")
print(f"expected CCNR for 300 SI grid (22.83%) + 200 NB, no noise: {(300*0.2283 + 200*(s>1).mean())/500*100:.1f}%; with 300 noisy counted as 0: {(300*0.2283 + 200*(s>1).mean())/800*100:.1f}%")
