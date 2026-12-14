"""Window of the admixture weight p in which the witness and the PPT condition both hold at five standard deviations of
the two-stage bootstrap (single-copy job db0cks6p9f3c73dakfeg on ibm_aachen; section "Certification on ibm_aachen").
B = 10000 replicas in 20 independent chunks of 500 (seed [8, chunk]); the grid of p has the step 0.001.
Resumable: every chunk is stored in out/ckpt_window/. Run after code/prepare_workspace.py:
    python code/single_copy_window/window_5sigma.py   ->   code/single_copy_window/out/window_B10000.json"""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.path.join(HERE, ".."))
sys.path.insert(0, "single_copy_numbers/lib"); sys.dont_write_bytecode = True
import numpy as np, analysis as A
from common import PLAN, WYNIKI
OUT = os.path.join(HERE, "out"); CK = os.path.join(OUT, "ckpt_window"); os.makedirs(CK, exist_ok=True)
plan = json.load(open(PLAN / "plan.json")); pj = A.Proj(plan["design"])
K, h = A.load_counts(WYNIKI / "db0cks6p9f3c73dakfeg.npz")
PS = [round(x, 3) for x in np.arange(0.130, 0.1561, 0.001)]
est = A.estimate(K, pj, PS); W = np.array([est[p]["W"] for p in PS]); L = np.array([est[p]["lam"] for p in PS])
allW, allL = [], []
for part in range(20):
    fp = os.path.join(CK, f"p{part:02d}.npz")
    if not os.path.exists(fp):
        bs = A.bootstrap(K, pj, PS, 500, np.random.default_rng([8, part]), True)
        np.savez(fp + ".tmp.npz", W=np.array([bs[p]["W"] for p in PS]), L=np.array([bs[p]["lam"] for p in PS])); os.replace(fp + ".tmp.npz", fp)
    d = np.load(fp); allW.append(d["W"]); allL.append(d["L"]); print("chunk", part + 1, "of 20", flush=True)
aW = np.concatenate(allW, 1); aL = np.concatenate(allL, 1)
zW = (W - 1) / aW.std(1, ddof=1); zL = L / aL.std(1, ddof=1)
zWp = np.array([(W - 1) / w.std(1, ddof=1) for w in allW]); zLp = np.array([L / l.std(1, ddof=1) for l in allL])
ok = [p for p, a, b in zip(PS, zW, zL) if a >= 5 and b >= 5]; i = PS.index(0.14)
res = dict(B=int(aW.shape[1]), ps=PS, zW=zW.tolist(), zL=zL.tolist(), window=[ok[0], ok[-1]], n_ok=len(ok),
           p014=dict(W=float(W[i]), lam=float(L[i]), sdW=float(aW[i].std(ddof=1)), sdL=float(aL[i].std(ddof=1)), zW=float(zW[i]), zL=float(zL[i]),
                     zW_spread_between_chunks=float(zWp[:, i].std(ddof=1)), zL_spread_between_chunks=float(zLp[:, i].std(ddof=1))))
json.dump(res, open(os.path.join(OUT, "window_B10000.json"), "w"), indent=1)
print("window:", res["window"], res["p014"])
for p, a, b in zip(PS, zW, zL): print(f"{p:.3f} zW {a:6.2f} zL {b:6.2f}")
