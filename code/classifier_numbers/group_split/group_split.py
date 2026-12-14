"""Classifier with group split (variant A): identical feature vectors
always in one part, also in CV (StratifiedGroupKFold; test = fold 0, like V4/K1).
Blocks (group checkpoint json after each): G1 RF 8 features, G2 RF 6 features, G3 Lasso LR 8 features (5 seeds);
G4 data for figure 1 (seed 42) -> fig1g_data.npz, fig1g_statistics.json, fig1g_quality.json, fig1g_models.pkl;
G5 curves over t for Horodecki a=0.3,0.5,0.7."""
import os, sys, json, pickle, numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import roc_curve, auc
TU = os.path.dirname(os.path.abspath(__file__))
SEPD = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../classifier_dataset"))
sys.path.insert(0, SEPD); from common import cechy, horodecki, marg  # noqa
TU = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(TU, "group_split.json"); W = json.load(open(OUT)) if os.path.exists(OUT) else {}
def zapisz(): json.dump(W, open(OUT + ".tmp", "w"), indent=1); os.replace(OUT + ".tmp", OUT)
Z = np.load(os.path.join(SEPD, "dataset.npz"), allow_pickle=True)
U = Z["cert"] | (Z["y"] == 0)
X, y, fam, par = Z["X"][U], Z["y"][U], Z["fam"].astype(str)[U], Z["par"][U]
assert len(y) == 13428
_, grp = np.unique(np.round(X, 12), axis=0, return_inverse=True); grp = grp.ravel()
def strat(f):
    u, c = np.unique(f, return_counts=True); duze = set(u[c >= 10])
    return np.array([x if x in duze else f"_{x[:3]}" for x in f])
def model(r, s):
    if r == "RF": return RandomForestClassifier(n_estimators=500, random_state=s, n_jobs=20)
    return make_pipeline(StandardScaler(), PolynomialFeatures(degree=2, include_bias=False),
                         LogisticRegression(penalty="l1", solver="saga", C=0.05, max_iter=10000, random_state=s))
def protokol(r, s, cols):
    tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, strat(fam), grp))
    assert not set(grp[tr]) & set(grp[te])
    cvs = list(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X[tr], y[tr], grp[tr]))
    m = model(r, s); sc = cross_val_predict(m, X[tr][:, cols], y[tr], cv=cvs, method="predict_proba")[:, 1]
    fpr, tpr, th = roc_curve(y[tr], sc); j = next(i for i in range(len(fpr)) if fpr[i] > 0)
    T0 = float(th[j - 1]); T1 = float(th[np.where(fpr <= 1e-3)[0][-1]])
    m.fit(X[tr][:, cols], y[tr]); p = m.predict_proba(X[te][:, cols])[:, 1]
    return m, tr, te, sc, p, T0, T1
SEEDS = (42, 0, 1, 2, 7)
for blok, r, cols in (("G1", "RF", list(range(8))), ("G2", "RF", list(range(6))), ("G3", "LR", list(range(8)))):
    for s in SEEDS:
        k = f"{blok}_{s}"
        if k in W: continue
        m, tr, te, sc, p, T0, T1 = protokol(r, s, cols); be = y[te] == 1
        W[k] = dict(T0=T0, T1=T1, rec0=float((p[be] >= T0).mean()), rec1=float((p[be] >= T1).mean()),
                    fp0=int((p[~be] >= T0).sum()), fp1=int((p[~be] >= T1).sum()), n_be=int(be.sum()), n_sep=int((~be).sum()),
                    auc=float(auc(*roc_curve(y[te], p)[:2])),
                    rodziny={f: [int((p[fam[te] == f] >= T0).sum()), int((p[fam[te] == f] >= T1).sum()), int((fam[te] == f).sum())]
                             for f in np.unique(fam[te])})
        zapisz(); print(k, {a: b for a, b in W[k].items() if a != "rodziny"}, flush=True)
if not os.path.exists(os.path.join(TU, "fig1g_data.npz")):
    rf, tr, te, s_rf, h_rf, T_rf, T1_rf = protokol("RF", 42, list(range(8)))
    lr, tr2, te2, s_lr, h_lr, T_lr, _ = protokol("LR", 42, list(range(8)))
    assert (tr == tr2).all() and (te == te2).all()
    coef = lr.named_steps["logisticregression"].coef_[0]
    names = lr.named_steps["polynomialfeatures"].get_feature_names_out(["S1", "S2", "G1", "G2", "D1", "D2", "C3", "C4"])
    def cm(s, yy, T): return [int(((yy == 0) & (s < T)).sum()), int(((yy == 0) & (s >= T)).sum()), int(((yy == 1) & (s < T)).sum()), int(((yy == 1) & (s >= T)).sum())]
    fpr, tpr, th = roc_curve(y[tr], s_rf); j = next(i for i in range(len(fpr)) if fpr[i] > 0)
    st = {"n": int(len(y)), "n_train": int(len(tr)), "n_train_be": int(y[tr].sum()), "n_train_sep": int((y[tr] == 0).sum()),
          "auc_rf_cv": float(auc(*roc_curve(y[tr], s_rf)[:2])), "auc_rf_test": float(auc(*roc_curve(y[te], h_rf)[:2])),
          "auc_lr_cv": float(auc(*roc_curve(y[tr], s_lr)[:2])), "auc_lr_test": float(auc(*roc_curve(y[te], h_lr)[:2])),
          "T_rf": T_rf, "T_lr": T_lr, "rf_zeroFP_tpr_cv": float(tpr[j - 1]),
          "rf_test_at_T": [float((h_rf[y[te] == 1] >= T_rf).mean()), int((h_rf[y[te] == 0] >= T_rf).sum())],
          "lasso_nonzero": int((coef != 0).sum()), "lasso_total": int(len(coef)),
          "rf_cv_cm05": cm(s_rf, y[tr], 0.5), "lr_cv_cm05": cm(s_lr, y[tr], 0.5), "cm_test_zeroFP": cm(h_rf, y[te], T_rf)}
    json.dump(st, open(os.path.join(TU, "fig1g_statistics.json"), "w"), indent=1)
    fam_plot = np.where(np.char.startswith(fam, "SEP_"), "Sep", fam)
    np.savez(os.path.join(TU, "fig1g_data.npz"), X_tr=X[tr], y_tr=y[tr], fam_tr=fam_plot[tr], s_rf=s_rf, s_lr=s_lr,
             h_rf=h_rf, h_lr=h_lr, y_te=y[te], coef=coef, names=names)
    pickle.dump({"rf": rf, "lr": lr, "T_rf": T_rf, "T_lr": T_lr}, open(os.path.join(TU, "fig1g_models.pkl"), "wb"))
    print("G4", st, flush=True)
if "G4_jakosc" not in W:
    rod = {}
    for f in np.unique(fam):
        v = [W[f"G1_{s}"]["rodziny"][f] for s in SEEDS if f in W[f"G1_{s}"]["rodziny"]]
        if f.startswith("SEP_") or not v: continue
        n = sum(x[2] for x in v); rod[f] = {"n": n, "zeroFP": sum(x[0] for x in v) / n, "fpr01": sum(x[1] for x in v) / n}
    st = json.load(open(os.path.join(TU, "fig1g_statistics.json")))
    json.dump({"rodziny": rod, "cm_test_zeroFP": st["cm_test_zeroFP"], "T_rf": st["T_rf"]}, open(os.path.join(TU, "fig1g_quality.json"), "w"), indent=1)
    W["G4_jakosc"] = rod; zapisz()
if "G5" not in W:
    M = pickle.load(open(os.path.join(TU, "fig1g_models.pkl"), "rb")); tt = np.linspace(0, 0.3, 61); w = {"t": tt.tolist()}
    for a in (0.3, 0.5, 0.7):
        r0 = horodecki(a); A_, B_ = marg(r0)
        F_ = np.array([cechy((1 - t) * r0 + t * np.kron(A_, B_)) for t in tt])
        w[f"a{a}"] = {"RF": M["rf"].predict_proba(F_)[:, 1].tolist(), "LR": M["lr"].predict_proba(F_)[:, 1].tolist()}
    w["progi"] = {"RF": M["T_rf"], "LR": M["T_lr"]}; W["G5"] = w; zapisz(); print("G5 zapisane", flush=True)
print("=== group ready ===")
