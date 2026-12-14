"""SI table S2 (correlation-ellipsoid entropy) recomputed from scratch.

T_ab = Tr[rho (Lambda_a x Lambda_b)], Gell-Mann matrices with Tr[Lambda_a Lambda_b] = 2 delta_ab (a, b = 1..8).
H_sigma = -sum_i s_i ln s_i, s_i = sigma_i(T) / sum_j sigma_j(T). Active channels = rank of T (sigma_i > 1e-10).
States: the chessboard (1,1,2,1,1,3) and Horodecki a = 0.5 of the table, the maximally entangled two-qutrit state
|Phi+> = sum_i |ii>/sqrt(3) (the numbers of the 'NPT Bell' row), the two-qubit-like |Psi+> = (|01>+|10>)/sqrt(2)
(the label of that row), Tiles and Pyramid, and the 7 500 separable states of the classification set, regenerated
with the generators and seeds of e2_dataset.py (features checked against parts/sep_*.npz), plus the 2 000 chessboard
states of the classification set (every distinct state of the grid used there).
Output: table_S2_ellipsoid.json. Run from anywhere: python table_S2_ellipsoid.py --sep-dir <code/classifier_dataset>"""
import argparse, json, os, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--sep-dir", required=True); ap.add_argument("--out", default="table_S2_ellipsoid.json")
A = ap.parse_args(); OUTP = os.path.abspath(A.out)
sys.path.insert(0, os.path.abspath(A.sep_dir)); os.chdir(A.sep_dir)
import common as W
import e2_dataset as E2
from e0_audit_labels import odtworz

L = []
for (i, j) in ((0, 1), (0, 2), (1, 2)):
    M = np.zeros((3, 3), complex); M[i, j] = M[j, i] = 1; L.append(M)
    M = np.zeros((3, 3), complex); M[i, j] = -1j; M[j, i] = 1j; L.append(M)
L.append(np.diag([1, -1, 0]).astype(complex)); L.append(np.diag([1, 1, -2]).astype(complex) / np.sqrt(3))
for a in range(8):
    for b in range(8):
        assert abs(np.trace(L[a] @ L[b]) - 2 * (a == b)) < 1e-12
KR = np.array([[np.kron(a, b) for b in L] for a in L])


def opis(r):
    T = np.einsum("ij,abji->ab", r, KR).real
    s = np.linalg.svd(T, compute_uv=False); p = s / s.sum(); q = p[p > 1e-12]
    return dict(H=float(-(q * np.log(q)).sum()), H_over_ln8=float(-(q * np.log(q)).sum() / np.log(8)), rank=int((s > 1e-10).sum()),
                normF=float(np.linalg.norm(T)), sigma1=float(s[0]), nonzero=int((np.abs(T) > 1e-12).sum()), sv=s.tolist())


out = {"definition": __doc__, "states": {}}
phi = np.zeros(9); phi[[0, 4, 8]] = 1 / np.sqrt(3); psi = np.zeros(9); psi[[1, 3]] = 1 / np.sqrt(2)
for nm, r in (("chess(1,1,2,1,1,3)", W.chess((1, 1, 2, 1, 1, 3))), ("Horodecki a=0.5", W.horodecki(0.5)),
              ("Phi+ (3x3 maximally entangled)", np.outer(phi, phi)), ("Psi+ (|01>+|10>)/sqrt2", np.outer(psi, psi)),
              ("Tiles", W.tiles()), ("Pyramid", W.pyramid())):
    out["states"][nm] = opis(r); print(nm, {k: v for k, v in out["states"][nm].items() if k != "sv"}, flush=True)
# separable class of the classification set
dist = {}
allH = []
for i, (k, fn) in enumerate(E2.GEN.items()):
    n = 500 if k == "kulaGB" else 1000
    rng = np.random.default_rng([2929, i]); Xs = np.load(os.path.join("parts", f"sep_{k}.npz"))["X"]
    H, rk, nf, nz = [], [], [], []
    for j in range(n):
        r, _ = fn(rng)
        d = np.abs(np.array(W.cechy(r)) - Xs[j]).max(); assert d < 1e-9, (k, j, d)
        o = opis(r); H.append(o["H"]); rk.append(o["rank"]); nf.append(o["normF"]); nz.append(o["nonzero"])
    H = np.array(H); allH += H.tolist()
    dist[k] = dict(n=n, H_median=float(np.median(H)), H_q05=float(np.quantile(H, 0.05)), H_q95=float(np.quantile(H, 0.95)),
                   H_min=float(H.min()), H_max=float(H.max()), frac_H_below_chess=float((H < out["states"]["chess(1,1,2,1,1,3)"]["H"]).mean()),
                   rank_counts={int(u): int(c) for u, c in zip(*np.unique(rk, return_counts=True))},
                   normF_median=float(np.median(nf)), nonzero_median=float(np.median(nz)))
    print(k, {q: v for q, v in dist[k].items()}, flush=True)
allH = np.array(allH)
out["separable_class"] = dict(per_generator=dist, all=dict(n=len(allH), H_median=float(np.median(allH)), H_q05=float(np.quantile(allH, 0.05)),
                                                          H_q95=float(np.quantile(allH, 0.95)), H_min=float(allH.min()), H_max=float(allH.max()),
                                                          H_max_over_ln8=float(allH.max() / np.log(8)),
                                                          frac_below_chess=float((allH < out["states"]["chess(1,1,2,1,1,3)"]["H"]).mean())))
# chessboard family of the classification set
st = odtworz()
Hc = np.array([opis(r)["H"] for r in st["Chess"]]); rc = np.array([opis(r)["rank"] for r in st["Chess"]])
out["chess_family"] = dict(n=len(Hc), H_median=float(np.median(Hc)), H_min=float(Hc.min()), H_max=float(Hc.max()),
                           H_q05=float(np.quantile(Hc, 0.05)), H_q95=float(np.quantile(Hc, 0.95)),
                           rank_counts={int(u): int(c) for u, c in zip(*np.unique(rc, return_counts=True))})
print("chess family", out["chess_family"], "\nSEP all", out["separable_class"]["all"], flush=True)
json.dump(out, open(OUTP, "w"), indent=1)
print("written", OUTP)
