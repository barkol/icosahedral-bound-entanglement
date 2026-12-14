"""Audit: bootstrap after shots (my) + sensitivity analysis. Incremental log to data/a4_results.json (count-if-missing)."""
import json, os, numpy as np
from recon import *
K = load_K(); p0 = 0.14
OUT = "data/a4_results.json"
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
def save(): json.dump(res, open(OUT, "w"), indent=1, default=float)
rng = np.random.default_rng(2026)
def resample(K):
    flat = K.reshape(-1, 16); n = flat.sum(1)
    return rng.multinomial(n, flat / n[:, None]).reshape(K.shape)
V = np.load(SRC + "data/ensemble4.npz")["V"]
def ideal_vec(j):
    if j < 4:
        U, s, Vh = np.linalg.svd(V[:, j].reshape(3, 3)); v9 = (U[:, :2] * s[:2]) @ Vh[:2]; v9 = v9.reshape(9) / np.linalg.norm(v9)
    else:
        v9 = np.zeros(9); v9[j - 4] = 1
    v = np.zeros(16, complex); v[CODE] = v9; return v
def variant(name, Kx, fn, B=200):
    if name in res: return res[name]
    st = fn(Kx); vals = []
    for b in range(B):
        vals.append(fn(resample(Kx)))
    sdW = np.std([v["W"] for v in vals], ddof=1); sdL = np.std([v["lam"] for v in vals], ddof=1)
    sdL16 = np.std([v["lam16"] for v in vals], ddof=1)
    r = dict(st, sdW=sdW, sdL=sdL, zW=(st["W"] - 1) / sdW, zL=st["lam"] / sdL, sdL16=sdL16, zL16=st["lam16"] / sdL16)
    res[name] = r; save()
    print(f"{name:55s} W {st['W']:.5f} ({r['zW']:+6.1f}s)  lam {st['lam']:+.5f} ({r['zL']:+6.1f}s)  lam16 {st['lam16']:+.5f} ({r['zL16']:+5.1f}s) tr {st['tr_code']:.4f}", flush=True)
    return r
def base(Kx, p=p0, sel=None, emod=None, mit=True, kal_sel=None):
    e0, e1 = readout(Kx, kal_sel)
    if emod: e0, e1 = emod(e0, e1)
    R = slot_rhos(Kx, Ainv_from(e0, e1) if mit else None)
    return stats(mixture(R, p, sel))
# wiernosci slotow (moje)
e0, e1 = readout(K); R = slot_rhos(K, Ainv_from(e0, e1))
fid = np.array([np.real(ideal_vec(slot_state[i]).conj() @ R[i] @ ideal_vec(slot_state[i])) for i in range(len(slots))])
res["sloty"] = [dict(slot=i, b=int(slots[i][0]), t=int(slot_tile[i]), stan=int(slot_state[i]), F=float(fid[i])) for i in range(len(slots))]
save()
for i in np.argsort(fid)[:6]:
    print("  worst slots: tile", slot_tile[i], plan["tiles"][slot_tile[i]], "stan", slot_state[i], "F", fid[i].round(4))
memb = slot_state < 4
variant("basic (multiplicative mitigation, p=0.14)", K, base)
variant("without readout mitigation", K, lambda k: base(k, mit=False))
def e_kaf22_backend(e0, e1):
    e0 = e0.copy(); e1 = e1.copy(); e1[22, 0] = 0.0266; e0[22, 0] = 0.0327; return e0, e1
variant("tile 22: e qubit 127 from IBM calibration (not from task)", K, lambda k: base(k, emod=e_kaf22_backend))
sel22 = np.array([not (slot_tile[i] == 22 and slot_state[i] < 4) for i in range(len(slots))])
variant("without slot of member on tile 22", K, lambda k: base(k, sel=sel22))
worst = np.array([True] * len(slots))
for j in range(4):
    idx = [i for i in range(len(slots)) if slot_state[i] == j]; worst[idx[np.argmin(fid[idx])]] = False
variant("without the worst slot of each member", K, lambda k: base(k, sel=worst))
half = np.ones(len(slots), bool)
for j in range(4):
    idx = np.array([i for i in range(len(slots)) if slot_state[i] == j]); o = idx[np.argsort(fid[idx])]
    half[o[:len(o) // 2]] = False
variant("only better half of member slots", K, lambda k: base(k, sel=half))
for f in (0.8, 1.2, 1.5):
    variant(f"e0,e1 x {f} (reading systematicity)", K, lambda k, f=f: base(k, emod=lambda a, b: (a * f, b * f)))
kc = [c for c, ci in enumerate(D["circuits"]) if ci["kind"] == "kal"]
variant(f"calibration only from circuits {kc[:2]}", K, lambda k: base(k, kal_sel=kc[:2]))
variant(f"calibration only from circuits {kc[2:]}", K, lambda k: base(k, kal_sel=kc[2:]))
for p in (0.10, 0.12, 0.16, 0.18, 0.20):
    variant(f"p = {p}", K, lambda k, p=p: base(k, p=p))
# --- additional variants (drift: tiles 6 and 22; worst slot of tile 13)
bad = lambda tl: np.array([not (slot_tile[i] in tl and slot_state[i] < 4) for i in range(len(slots))])
variant("without member slots on tiles 6, 13, 22 (drift/anomalies)", K, lambda k: base(k, sel=bad({6, 13, 22})))
for p in (0.02, 0.04, 0.06):
    variant(f"p = {p}", K, lambda k, p=p: base(k, p=p))
