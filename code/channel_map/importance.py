"""Importance of RF classifier features with group split (task 7c, SI section "Physical interpretation").

(a) permutation importance on the test set (held-out, seed 42, fold 0 StratifiedGroupKFold as in
    group_split.py); metrics: drop in ROC AUC and drop in recall at zero FP threshold (T_rf), 30 permutations;
    additionally group importance (S1+S2, G1+G2, D1+D2, C3+C4), because features are strongly correlated;
(b) ROC AUC of a single feature on the full certified set (13,428 states), symmetrized AUC
    max(AUC, 1-AUC) with direction;
(c) largest Lasso coefficients (LR L1 on degree-2 polynomial features) from fig1g_data.npz.
Control: model from fig1g_models.pkl on reconstructed X_te yields exactly h_rf.
Result: importance.json, log: importance.log."""
import os, sys, json, pickle, time
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, roc_curve, auc

TU = os.path.dirname(os.path.abspath(__file__))
W = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SEPD = os.path.join(W, "classifier_dataset")
GRUP = os.path.join(W, "classifier_numbers/group_split")
LOGF = open(os.path.join(TU, "importance.log"), "a")
NAZWY = ["S1", "S2", "G1", "G2", "D1", "D2", "C3", "C4"]


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True); LOGF.write(s + "\n"); LOGF.flush()


Z = np.load(os.path.join(SEPD, "dataset.npz"), allow_pickle=True)
U = Z["cert"] | (Z["y"] == 0)
X, y, fam = Z["X"][U], Z["y"][U], Z["fam"].astype(str)[U]
assert len(y) == 13428
_, grp = np.unique(np.round(X, 12), axis=0, return_inverse=True); grp = grp.ravel()


def strat(f):
    u, c = np.unique(f, return_counts=True); duze = set(u[c >= 10])
    return np.array([x if x in duze else f"_{x[:3]}" for x in f])


tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, strat(fam), grp))
D = np.load(os.path.join(GRUP, "fig1g_data.npz"), allow_pickle=True)
assert np.array_equal(D["X_tr"], X[tr]) and np.array_equal(D["y_te"], y[te])
M = pickle.load(open(os.path.join(GRUP, "fig1g_models.pkl"), "rb"))
rf, T = M["rf"], M["T_rf"]
rf.set_params(n_jobs=24)
Xte, yte = X[te], y[te]
p0 = rf.predict_proba(Xte)[:, 1]
assert np.abs(p0 - D["h_rf"]).max() < 1e-12, "model does not reproduce h_rf"
be = yte == 1


def miary(p):
    return float(roc_auc_score(yte, p)), float((p[be] >= T).mean()), int((p[~be] >= T).sum())


auc0, rec0, fp0 = miary(p0)
log(f"test: n={len(yte)} (BE {be.sum()}, SEP {(~be).sum()}), AUC={auc0:.4f}, recall@T={rec0:.4f}, FP={fp0}")

NP = 30
rng = np.random.default_rng(20261001)
grupy = {"S1": [0], "S2": [1], "G1": [2], "G2": [3], "D1": [4], "D2": [5], "C3": [6], "C4": [7],
         "S1+S2": [0, 1], "G1+G2": [2, 3], "D1+D2": [4, 5], "C3+C4": [6, 7]}
perm = {}
for g, cols in grupy.items():
    da, dr, fp = [], [], []
    for _ in range(NP):
        Xp = Xte.copy(); idx = rng.permutation(len(Xp))
        Xp[:, cols] = Xte[idx][:, cols]          # same row permutation for entire group
        a, r, f = miary(rf.predict_proba(Xp)[:, 1])
        da.append(auc0 - a); dr.append(rec0 - r); fp.append(f)
    perm[g] = dict(dAUC_mean=float(np.mean(da)), dAUC_std=float(np.std(da)),
                   drecall_mean=float(np.mean(dr)), drecall_std=float(np.std(dr)), FP_mean=float(np.mean(fp)))
    log(f"perm {g:6s}: dAUC={np.mean(da):.4f}+-{np.std(da):.4f}  drecall@T={np.mean(dr):.4f}+-{np.std(dr):.4f}  FP={np.mean(fp):.1f}")

# (b) single-feature AUC, full certified set
jedna = {}
for j, nm in enumerate(NAZWY):
    a = float(roc_auc_score(y, X[:, j]))
    jedna[nm] = dict(AUC_raw=a, AUC=max(a, 1 - a), kierunek="wieksza => BE" if a >= 0.5 else "mniejsza => BE",
                     zero_wariancji_BE=bool(np.ptp(X[y == 1, j]) == 0))
    log(f"AUC1 {nm}: {max(a, 1 - a):.4f} ({jedna[nm]['kierunek']})")
# additionally: BE fractions with C3 = C4 = 0 (isospectral PT) - for interpretation
c0 = (np.abs(X[:, 6]) < 1e-12) & (np.abs(X[:, 7]) < 1e-12)
frac = {"BE_C34_zero": float(c0[y == 1].mean()), "SEP_C34_zero": float(c0[y == 0].mean()),
        "BE_C34_zero_per_rodzina": {f: float(c0[fam == f].mean()) for f in np.unique(fam[y == 1])}}
log("C3=C4=0:", frac)

# (c) Lasso
coef, names = D["coef"], D["names"].astype(str)
o = np.argsort(-np.abs(coef))
lasso = dict(niezerowe=int((coef != 0).sum()), wszystkie=int(len(coef)),
             top=[dict(cecha=names[i], wsp=float(coef[i])) for i in o[:10] if coef[i] != 0])
log("Lasso top:", [(d["cecha"], round(d["wsp"], 3)) for d in lasso["top"]])

# RF impurity importance (only for comparison, inflated with correlated features)
mdi = {nm: float(v) for nm, v in zip(NAZWY, rf.feature_importances_)}
wyn = dict(opis=__doc__, test=dict(n=int(len(yte)), n_BE=int(be.sum()), n_SEP=int((~be).sum()),
                                   AUC=auc0, recall_przy_T=rec0, FP_przy_T=fp0, T_rf=float(T)),
           permutacyjna=perm, n_permutacji=NP, AUC_pojedynczej_cechy=jedna, C34_zero=frac,
           lasso=lasso, rf_MDI=mdi)
json.dump(wyn, open(os.path.join(TU, "waznosc.json.tmp"), "w"), indent=1)
os.replace(os.path.join(TU, "waznosc.json.tmp"), os.path.join(TU, "importance.json"))
log("=== ready numbers ===")
