"""Classifier numbers of the article (classifier after correction of SEP class and BE labels).
Result: numbers.json (save after each block; resume skips completed blocks).
  L1 variant 6 features (only realignment) in protocol A, 5 seeds -> contribution C3, C4
  L2 CCNR and range criterion on certified BE
  L3 windows t for margin noise: t_CCNR (S1 < 1) and t_DPS (DPS k=2), seeds Horodecki/Tiles/Pyramid
  L4 features G1/S1, D1/S1, D2 inside windows (certified states and invisible to CCNR)
  L5 P(BE) of new and old Lasso LR / RF along t for Horodecki a = 0.3, 0.5, 0.7"""
import os, sys, json, pickle, itertools, numpy as np
from scipy.optimize import brentq
TU = os.path.dirname(os.path.abspath(__file__))
SEPD = os.path.abspath(os.path.join(TU, "../classifier_dataset"))
sys.path.insert(0, SEPD)
from common import *  # noqa
TU = os.path.dirname(os.path.abspath(__file__))   # common overrides HERE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_curve

OUT = os.path.join(TU, "numbers.json")
L = json.load(open(OUT)) if os.path.exists(OUT) else {}


def pisz(k, v):
    L[k] = v; zapisz_json(OUT, L); print(f"[{k}] zapisane", flush=True)


Z = np.load(os.path.join(SEPD, "dataset.npz"), allow_pickle=True)
U = Z["cert"] | (Z["y"] == 0)
X, y, fam = Z["X"][U], Z["y"][U], Z["fam"].astype(str)[U]


def strat(f):
    u, c = np.unique(f, return_counts=True); duze = set(u[c >= 10])
    return np.array([x if x in duze else f"_{x[:3]}" for x in f])


# ------------------------------------------------ L1
if "L1" not in L:
    wyn = {}
    for nazwa, cols in (("8", list(range(8))), ("6", [0, 1, 2, 3, 4, 5])):
        r = []
        for seed in (42, 0, 1, 2, 7):
            idx = np.arange(len(y))
            tr, te = train_test_split(idx, test_size=0.2, stratify=strat(fam), random_state=seed)
            m = RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1)
            s = cross_val_predict(m, X[tr][:, cols], y[tr], cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
            fpr, tpr, th = roc_curve(y[tr], s); k = next(j for j in range(len(fpr)) if fpr[j] > 0)
            T0 = th[k - 1]; T1 = th[np.where(fpr <= 1e-3)[0][-1]]
            m.fit(X[tr][:, cols], y[tr]); p = m.predict_proba(X[te][:, cols])[:, 1]
            r.append([float((p[y[te] == 1] >= T0).mean()), float((p[y[te] == 1] >= T1).mean()),
                      int((p[y[te] == 0] >= T0).sum()), int((p[y[te] == 0] >= T1).sum())])
        wyn[nazwa] = r
        print(nazwa, np.round(np.array(r), 4).tolist(), flush=True)
    pisz("L1", wyn)

# ------------------------------------------------ L2
if "L2" not in L:
    be = y == 1
    ccnr = float((X[be, 0] > 1 + 1e-9).mean())      # tolerance: clean products have S1 = 1 with precision 1e-15
    ccnr_fp = float((X[~be, 0] > 1 + 1e-9).mean())
    # range criterion (image not spread by product vectors): Horodecki (analytically, P. Horodecki 1997),
    # chessboards (F > 0 for all), clean Tiles/Pyramid (UPB); full-rank states: no.
    par = Z["par"][U]
    rng_det = np.isin(fam, ["Horo", "Chess"]) | (np.isin(fam, ["Tiles", "Pyramid"]) & (par == 0))
    pisz("L2", {"ccnr_tpr": ccnr, "ccnr_fpr": ccnr_fp, "range_tpr": float(rng_det[be].mean()),
                "n_be": int(be.sum()), "n_sep": int((~be).sum()),
                "rodziny_be": {f: int((fam == f).sum()) for f in np.unique(fam[be])}})


# ------------------------------------------------ L3
def mn(r, t):
    A, B = marg(r); return (1 - t) * r + t * np.kron(A, B)


def dps_t_mn(r0, k=2):
    import cvxpy as cp
    kol = []
    for occ in itertools.combinations_with_replacement(range(3), k):
        v = np.zeros(3 ** k)
        for p in set(itertools.permutations(occ)):
            v[int("".join(map(str, p)), 3)] = 1
        kol.append(v / np.linalg.norm(v))
    V = np.kron(np.eye(3), np.array(kol).T)
    Xv = cp.Variable((V.shape[1], V.shape[1]), hermitian=True); t = cp.Variable()
    Om = V @ Xv @ V.T; dims = [3] * (k + 1)
    red, dd = Om, list(dims)
    for _ in range(k - 1):
        red = cp.partial_trace(red, dd, axis=len(dd) - 1); dd = dd[:-1]
    A, B = marg(r0)
    cons = [Xv >> 0, t >= 0, t <= 1, red == (1 - t) * r0 + t * np.kron(A, B)]
    for j in range(1, k + 1):
        o = Om
        for ax in range(k + 1 - j, k + 1):
            o = cp.partial_transpose(o, dims, axis=ax)
        cons.append(o >> 0)
    pr = cp.Problem(cp.Minimize(t), cons); pr.solve(solver="MOSEK", mosek_params={"MSK_IPAR_NUM_THREADS": 1})
    assert pr.status == "optimal"
    return float(t.value)


def t_ccnr(r0):
    f = lambda t: cechy(mn(r0, t))[0] - 1
    return 0.0 if f(0) <= 0 else brentq(f, 0, 1)


A_GRID = [round(a, 2) for a in np.linspace(0.1, 0.9, 9)]
if "L3" not in L:
    w = {}
    for a in A_GRID:
        r0 = horodecki(a); w[f"Horo_{a}"] = {"t_ccnr": t_ccnr(r0), "t_dps": dps_t_mn(r0)}
        print(a, w[f"Horo_{a}"], flush=True)
    for nz, r0 in (("Tiles", tiles()), ("Pyramid", pyramid())):
        w[nz] = {"t_ccnr": t_ccnr(r0), "t_dps": dps_t_mn(r0)}
    pisz("L3", w)

# ------------------------------------------------ L4
if "L4" not in L:
    w = {}
    for grupa, nasiona in (("Horo", [(f"Horo_{a}", horodecki(a)) for a in A_GRID]),
                           ("Tiles", [("Tiles", tiles())]), ("Pyramid", [("Pyramid", pyramid())])):
        F_ = []
        for k, r0 in nasiona:
            t1, t2 = L["L3"][k]["t_ccnr"], L["L3"][k]["t_dps"]
            if t2 <= t1: continue
            for t in np.linspace(t1, t2, 40)[1:-1]:
                F_.append(cechy(mn(r0, t)))
        F_ = np.array(F_)
        w[grupa] = {"n": len(F_), "G1_S1": [float((F_[:, 2] / F_[:, 0]).min()), float((F_[:, 2] / F_[:, 0]).max())],
                    "D1_S1": [float((F_[:, 4] / F_[:, 0]).min()), float((F_[:, 4] / F_[:, 0]).max())],
                    "D2": [float(F_[:, 5].min()), float(F_[:, 5].max())]} if len(F_) else {"n": 0}
    # chessboards: certified MN_Chess with S1 < 1 from the set
    m = (fam == "MN_Chess") & (X[:, 0] < 1)
    w["Chess_MN_cert_S1lt1"] = {"n": int(m.sum()), "G1_S1": [float((X[m, 2] / X[m, 0]).min()), float((X[m, 2] / X[m, 0]).max())],
                                "D1_S1": [float((X[m, 4] / X[m, 0]).min()), float((X[m, 4] / X[m, 0]).max())]}
    m = (fam == "MN_Horo")
    w["Horo_MN_cert_zbior"] = {"n": int(m.sum()), "S1_max": float(X[m, 0].max())}
    pisz("L4", w)

# ------------------------------------------------ L5
if "L5" not in L:
    nowe = pickle.load(open(os.path.join(TU, "fig1_models.pkl"), "rb"))   # from fig1_data.py (seed 42)
    lr_old = pickle.load(open(os.path.join(REPO, "data/models/lr_cv.pkl"), "rb"))
    rf_old = pickle.load(open(os.path.join(REPO, "data/models/rf_cv.pkl"), "rb"))
    tt = np.linspace(0, 0.3, 61); w = {"t": tt.tolist()}
    for a in (0.3, 0.5, 0.7):
        F_ = np.array([cechy(mn(horodecki(a), t)) for t in tt])
        w[f"a{a}"] = {"LR_nowy": nowe["lr"].predict_proba(F_)[:, 1].tolist(), "RF_nowy": nowe["rf"].predict_proba(F_)[:, 1].tolist(),
                      "LR_stary": lr_old.predict_proba(F_)[:, 1].tolist(), "RF_stary": rf_old.predict_proba(F_)[:, 1].tolist(),
                      "t_dps": L["L3"][f"Horo_{a}"]["t_dps"], "t_ccnr": L["L3"][f"Horo_{a}"]["t_ccnr"]}
    w["progi"] = {"RF_nowy": nowe["T_rf"], "LR_nowy": nowe["T_lr"], "RF_stary": 0.692, "LR_stary": 0.5}
    pisz("L5", w)
print("=== numbers ready ===")
