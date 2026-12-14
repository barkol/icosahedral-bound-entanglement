"""Etap 3: experiments. Each result -> results/<klucz>.json (resume skips completed).
Protocol as in paper: 4:1 split (here stratified by family), zero-FP threshold from 5-fold CV
on training subset, applied once to held-out subset.
  A  main: full set, 5 seeds, RF and Lasso LR; recall/FP per family
  B  without SEP generator g: train without g, FP on entire g (generalize to new separable states)
  C  without BE family (Pyramid | Tiles, together with its MN and its separable noise): recall/FP on it
  D  models from paper (data/models/rf_cv.pkl, lr_cv.pkl) on the same families
  E  P(BE) curves across white and margin noise for Tiles and Pyramid (models from A and C)"""
import os, pickle, numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_curve
from common import *

log = Log("e3_experiments.log")
WY = os.path.join(TU, "results"); os.makedirs(WY, exist_ok=True)
Z = np.load(os.path.join(TU, "dataset.npz"), allow_pickle=True)
X_all, y_all, fam_all, cert_all = Z["X"], Z["y"], Z["fam"].astype(str), Z["cert"]
# Main variants: BE only with entanglement certificate (phase 0); SEP all (separable by construction).
U = cert_all | (y_all == 0)
X, y, fam, par = X_all[U], y_all[U], fam_all[U], Z["par"][U]
log(f"used: {U.sum()} from {len(U)} (discarded BE without certificate: {(~U).sum()})")
CERT = json.load(open(os.path.join(TU, "certificates.json")))
SEEDS = (42,) if SMOKE else (42, 0, 1, 2, 7)
GENS = ["sep5", "sepN", "sepReal", "sepSzum", "prodMieszany", "klasKorel", "kulaGB", "szum"]


def model(rodzaj, seed):
    if rodzaj == "RF":
        return RandomForestClassifier(n_estimators=100 if SMOKE else 500, random_state=seed, n_jobs=-1)
    return make_pipeline(StandardScaler(), PolynomialFeatures(degree=2, include_bias=False),
                         LogisticRegression(penalty="l1", solver="saga", C=0.05, max_iter=10000, random_state=seed))


def strat(f):
    """stratification labels: family, if >= 10 states, otherwise the class itself"""
    u, c = np.unique(f, return_counts=True); duze = set(u[c >= 10])
    return np.array([x if x in duze else f"_{x[:3]}" for x in f])


def trenuj(maska, rodzaj, seed):
    """4:1 split on mask, zero-FP threshold from training CV. Returns (model, threshold, idx_test)."""
    idx = np.where(maska)[0]
    tr, te = train_test_split(idx, test_size=0.2, stratify=strat(fam[idx]), random_state=seed)
    m = model(rodzaj, seed)
    s = cross_val_predict(m, X[tr], y[tr], cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                          method="predict_proba")[:, 1]
    fpr, tpr, th = roc_curve(y[tr], s)
    k = next(j for j in range(len(fpr)) if fpr[j] > 0)
    T0 = float(th[k - 1])                                   # zero FP in CV (may be inf)
    ok = np.where(fpr <= 1e-3)[0]; T1 = float(th[ok[-1]])   # FPR <= 0.1% w CV
    m.fit(X[tr], y[tr])
    return m, (T0, T1), te


def po_rodzinach(p, T, idx):
    """T: threshold or pair (T0, T1); returns number of BE marked at each threshold."""
    Ts = T if isinstance(T, tuple) else (T,)
    out = {}
    for f in np.unique(fam[idx]):
        sel = fam[idx] == f
        q = p[sel]
        out[f] = dict(n=int(sel.sum()), klasa=int(y[idx[sel][0]]), P_sr=float(q.mean()),
                      oznaczone_BE=[int((q >= t).sum()) for t in Ts])
    return out


def ocena(p, T, yy):
    from sklearn.metrics import roc_auc_score
    return dict(prog=list(T), AUC=float(roc_auc_score(yy, p)) if len(set(yy)) > 1 else None,
                recall=[float((p[yy == 1] >= t).mean()) for t in T],
                FP=[int((p[yy == 0] >= t).sum()) for t in T], n_sep=int((yy == 0).sum()))


def gotowe(k):
    return os.path.exists(os.path.join(WY, k + ".json"))


def zapisz(k, v):
    zapisz_json(os.path.join(WY, k + ".json"), v)


def rodzina_gen(f):
    return "szum" if f.startswith("SEP_szum_") else f[4:]


# ------------------------------------------------------------------ A
for rodzaj in ("RF", "LR"):
    for seed in SEEDS:
        k = f"A_{rodzaj}_{seed}"
        if gotowe(k): continue
        m, T, te = trenuj(np.ones(len(y), bool), rodzaj, seed)
        p = m.predict_proba(X[te])[:, 1]
        v = ocena(p, T, y[te]); v["rodziny"] = po_rodzinach(p, T, te)
        zapisz(k, v); log(f"{k}: threshold {T[0]:.3f}/{T[1]:.3f} AUC {v['AUC']:.4f} recall {v['recall'][0]:.4f}/{v['recall'][1]:.4f} FP {v['FP'][0]}/{v['FP'][1]} from {v['n_sep']}")
        if rodzaj == "RF" and seed == 42:
            pickle.dump((m, T), open(os.path.join(WY, "model_A_RF_42.pkl"), "wb"))

# ------------------------------------------------------------------ A0: labels from paper (no audit)
for seed in SEEDS:
    k = f"A0_RF_{seed}"
    if gotowe(k): continue
    Xs, ys, fs = X, y, fam
    X, y, fam = X_all, y_all, fam_all
    m, T, te = trenuj(np.ones(len(y), bool), "RF", seed)
    p = m.predict_proba(X[te])[:, 1]
    v = ocena(p, T, y[te]); v["rodziny"] = po_rodzinach(p, T, te)
    X, y, fam = Xs, ys, fs
    zapisz(k, v); log(f"{k}: threshold {T[0]:.3f}/{T[1]:.3f} AUC {v['AUC']:.4f} recall {v['recall'][0]:.4f}/{v['recall'][1]:.4f} FP {v['FP'][0]}/{v['FP'][1]} from {v['n_sep']}")

# ------------------------------------------------------------------ B
for rodzaj in ("RF", "LR"):
    for g in GENS:
        for seed in SEEDS[:2]:
            k = f"B_{rodzaj}_{g}_{seed}"
            if gotowe(k): continue
            wg = np.array([f.startswith("SEP_") and rodzina_gen(f) == g for f in fam])
            m, T, te = trenuj(~wg, rodzaj, seed)
            p = m.predict_proba(X[wg])[:, 1]
            pt = m.predict_proba(X[te])[:, 1]
            v = ocena(pt, T, y[te]); v.update(FP_na_g=[int((p >= t).sum()) for t in T], n_g=int(wg.sum()), P_sr_g=float(p.mean()))
            if g == "szum":
                v["szum_po_nasionach"] = po_rodzinach(p, T, np.where(wg)[0])
            zapisz(k, v); log(f"{k}: FP na pominietym {g}: {v['FP_na_g']} z {v['n_g']} (recall test {v['recall'][0]:.4f}/{v['recall'][1]:.4f})")

# ------------------------------------------------------------------ C
for rodzaj in ("RF", "LR"):
    for rodz in ("Pyramid", "Tiles"):
        for seed in SEEDS:
            k = f"C_{rodzaj}_{rodz}_{seed}"
            if gotowe(k): continue
            wr = np.isin(fam, [rodz, f"MN_{rodz}", f"SEP_szum_{rodz}"])
            m, T, te = trenuj(~wr, rodzaj, seed)
            p = m.predict_proba(X[wr])[:, 1]
            v = dict(prog=list(T), rodziny=po_rodzinach(p, T, np.where(wr)[0]))
            zapisz(k, v); log(f"{k}: " + ", ".join(f"{f} {d['oznaczone_BE']}/{d['n']}" for f, d in v["rodziny"].items()))
            if rodzaj == "RF" and seed == 42:
                pickle.dump((m, T), open(os.path.join(WY, f"model_C_RF_{rodz}_42.pkl"), "wb"))

# ------------------------------------------------------------------ D
if not gotowe("D_praca"):
    rf = pickle.load(open(os.path.join(REPO, "data/models/rf_cv.pkl"), "rb"))
    lr = pickle.load(open(os.path.join(REPO, "data/models/lr_cv.pkl"), "rb"))
    v = {}
    for nazwa, m, T in (("RF_praca", rf, 0.692), ("LR_praca", lr, 0.5)):
        p = m.predict_proba(X)[:, 1]
        v[nazwa] = po_rodzinach(p, T, np.arange(len(y)))
    zapisz("D_praca", v); log("D_praca: " + ", ".join(f"{f} {d['oznaczone_BE']}/{d['n']}" for f, d in v["RF_praca"].items()))

# ------------------------------------------------------------------ E
if not gotowe("E_krzywe"):
    eps = np.linspace(0, 1, 201); t = np.linspace(0, 1, 201)
    siatki = {}
    for nz, r0 in (("Tiles", tiles()), ("Pyramid", pyramid())):
        A_, B_ = marg(r0)
        siatki[f"bialy_{nz}"] = np.array([cechy(szum(r0, e)) for e in eps])
        siatki[f"MN_{nz}"] = np.array([cechy((1 - x) * r0 + x * np.kron(A_, B_)) for x in t])
    modele = {"A": pickle.load(open(os.path.join(WY, "model_A_RF_42.pkl"), "rb")),
              "C_bez_Pyramid": pickle.load(open(os.path.join(WY, "model_C_RF_Pyramid_42.pkl"), "rb")),
              "C_bez_Tiles": pickle.load(open(os.path.join(WY, "model_C_RF_Tiles_42.pkl"), "rb")),
              "praca": (pickle.load(open(os.path.join(REPO, "data/models/rf_cv.pkl"), "rb")), 0.692)}
    v = {"eps": eps.tolist(), "t": t.tolist(), "prog": {}, "P": {}}
    for mk, (m, T) in modele.items():
        v["prog"][mk] = list(T) if isinstance(T, tuple) else [T, T]
        for sk, F_ in siatki.items():
            v["P"][f"{mk}|{sk}"] = m.predict_proba(F_)[:, 1].tolist()
    zapisz("E_krzywe", v); log("E_curves stored")
log("=== etap 3 gotowy ===")
