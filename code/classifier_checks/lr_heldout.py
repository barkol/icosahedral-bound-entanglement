"""Lasso LR on withheld BE family and on withheld separable noise, GROUP PROTOCOL (full audit 01.10.2026).

Replaces LR numbers from classifier_dataset/e3_experiments.py (train_test_split + StratifiedKFold, no groups):
  "The Lasso model detects all the states of either withheld family" (C_LR_*) and
  "it classifies 14% of them as bound entangled" (B_LR_szum_*, 2 seeds).
Protocol as V4/b4_heldout.py (RF), only model = LR from e3 (StandardScaler + PolynomialFeatures(2) + L1, C = 0.05, saga):
  - group = identical feature vector (rounding 1e-12), data: dataset.npz, mask cert | SEP;
  - withheld set: family + its MN + its separable noise (C) or all SEP_szum_* (B);
  - from the training pool we remove states whose feature vector appears in the withheld set;
  - StratifiedGroupKFold(5) on the pool: fold 0 = reserved part; zero-FP and FPR <= 0.1% thresholds from group 5-fold CV training;
  - seeds 42, 0, 1, 2, 7.
Checkpoint: czesci/<klucz>.json after each run; resume skips completed. Aggregate result: lr_heldout.json."""
import os, sys, json, time, warnings, numpy as np
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import roc_curve
from joblib import Parallel, delayed

TU = os.path.dirname(os.path.abspath(__file__)); CZ = os.path.join(TU, "parts"); os.makedirs(CZ, exist_ok=True)
Z = np.load(os.path.join(TU, "..", "classifier_dataset", "dataset.npz"), allow_pickle=True)
U = Z["cert"] | (Z["y"] == 0)
X, y, fam = Z["X"][U], Z["y"][U], Z["fam"].astype(str)[U]
assert len(y) == 13428 and int(y.sum()) == 5928, (len(y), int(y.sum()))
_, grp = np.unique(np.round(X, 12), axis=0, return_inverse=True); grp = grp.ravel()
SEEDS = (42, 0, 1, 2, 7)
SMOKE = "--smoke" in sys.argv


def model(seed):
    return make_pipeline(StandardScaler(), PolynomialFeatures(degree=2, include_bias=False),
                         LogisticRegression(penalty="l1", solver="saga", C=0.05, max_iter=200 if SMOKE else 10000, random_state=seed))


def strat(f):
    u, c = np.unique(f, return_counts=True); big = set(u[c >= 10])
    return np.array([x if x in big else "_" + x[:3] for x in f])


def run(klucz, wmask, seed):
    out = os.path.join(CZ, klucz + ".json")
    if os.path.exists(out) and not SMOKE: return json.load(open(out))
    t = time.time()
    wg = set(grp[wmask]); pool = np.where(~wmask & ~np.isin(grp, list(wg)))[0]
    nleak = int((~wmask).sum() - len(pool))
    tr_i, te_i = next(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X[pool], strat(fam[pool]), grp[pool]))
    tr, te = pool[tr_i], pool[te_i]
    assert not set(grp[tr]) & set(grp[te]) and not set(grp[tr]) & wg
    cvs = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X[tr], y[tr], grp[tr]))
    m = model(seed)
    sc = cross_val_predict(m, X[tr], y[tr], cv=cvs, method="predict_proba", n_jobs=5)[:, 1]
    fpr, tpr, th = roc_curve(y[tr], sc); j = next(i for i in range(len(fpr)) if fpr[i] > 0)
    T0 = float(th[j - 1]); T1 = float(th[np.where(fpr <= 1e-3)[0][-1]])
    m.fit(X[tr], y[tr])
    pw = m.predict_proba(X[wmask])[:, 1]; pt = m.predict_proba(X[te])[:, 1]; fw = fam[wmask]
    rod = {f: [int((pw[fw == f] >= T0).sum()), int((pw[fw == f] >= T1).sum()), int((fw == f).sum())] for f in np.unique(fw)}
    v = dict(T0=T0, T1=T1, rodziny=rod, n_usunietych_przeciekow=nleak, n_wstrzymanych=int(wmask.sum()),
             test_rec0=float((pt[y[te] == 1] >= T0).mean()), test_fp0=int((pt[y[te] == 0] >= T0).sum()), sekundy=round(time.time() - t))
    if not SMOKE:
        json.dump(v, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out)
    print(klucz, rod, f"{v['sekundy']}s", flush=True)
    return v


jobs = []
for rodz in ("Pyramid", "Tiles"):
    for s in SEEDS: jobs.append((f"C_LR_{rodz}_{s}", np.isin(fam, [rodz, "MN_" + rodz, "SEP_szum_" + rodz]), s))
for s in SEEDS: jobs.append((f"B_LR_noise_{s}", np.array([f.startswith("SEP_szum_") for f in fam]), s))
if SMOKE: jobs = jobs[:1]
wyn = Parallel(n_jobs=5)(delayed(run)(k, wm, s) for k, wm, s in jobs)
if not SMOKE:
    W = dict(zip([k for k, _, _ in jobs], wyn))
    json.dump(W, open(os.path.join(TU, "lr_heldout.json"), "w"), indent=1)
    # podsumowanie (log)
    for rodz in ("Pyramid", "Tiles"):
        z0 = [W[f"C_LR_{rodz}_{s}"]["rodziny"][rodz][0] for s in SEEDS]; z1 = [W[f"C_LR_{rodz}_{s}"]["rodziny"][rodz][1] for s in SEEDS]
        print(f"{rodz} (n=100): zeroFP {z0}; FPR<=0.1% {z1}")
    sz = [sum(v[0] for f, v in W[f"B_LR_szum_{s}"]["rodziny"].items()) / sum(v[2] for v in W[f"B_LR_szum_{s}"]["rodziny"].values()) for s in SEEDS]
    sz1 = [sum(v[1] for f, v in W[f"B_LR_szum_{s}"]["rodziny"].items()) / sum(v[2] for v in W[f"B_LR_szum_{s}"]["rodziny"].values()) for s in SEEDS]
    print("SEP_szum withheld: percentage of BE marked zeroFP", [round(100 * x, 1) for x in sz], "FPR<=0.1%", [round(100 * x, 1) for x in sz1])
    print("=== completed ===")
