"""Detection map of the channels (data of the channel figure): computation layer.

For every certified BE state (dataset.npz, rows cert & y==1, same order as in e2_dataset.py)
the density matrix is rebuilt and four criteria are computed:
  ccnr   : ||R(rho)||_1 - 1                         (detected if > 1e-9)
  fnf    : ||R(rho_FNF)||_1 - 1, rho_FNF = filter normal form (Gittsovich et al. 2008):
           local filters A x B make both marginals = I/3 (iteration as in V3/window.py);
           detected if converged (deviation of the marginals < 1e-8) and the value > 1e-9
  dG3    : Re Tr R(rho)^3 - Re Tr R(rho^{T_A})^3, R in the convention of the documents; detected if |dG3| > 1e-9
           (witness valid under the promise: entangled state or separable on real vectors)
  F      : product-vector gap, luka_F (alternating maximisation, n_start=40); rank 9 -> F=0
           by definition (no optimisation); detected if F > 1e-9. Cases 1e-9 < F < 1e-6 are recomputed
           with n_start=400, it_max=5000 (protection against under-maximisation).
Classifier column: group_split.json (G1_s, 5 group splits, test = fold 0), recall at zero FP.

Checkpoint: czesci/<rodzina>_<k>.json after every chunk of 100 states; a restart skips finished chunks.
Output: map.json, map.npz. Log: compute_map.log. SMOKE=1 -> 6 states per family, directory smoke/.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys, json, time, importlib.util
import numpy as np
from multiprocessing import Pool
from scipy import linalg

TU = os.path.dirname(os.path.abspath(__file__))
W = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SEPD = os.path.join(W, "classifier_dataset")
TEOR = os.path.join(W, "theory_checks")
GRUP = os.path.join(W, "classifier_numbers/group_split")
sys.path.insert(0, SEPD)
import common as WS                                    # noqa: E402  (features, marg, pyramid, noise, ...)


def _laduj(nazwa, sciezka):
    spec = importlib.util.spec_from_file_location(nazwa, sciezka)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


T2 = _laduj("teoria_wspolne", os.path.join(TEOR, "common.py"))   # gap_F, realign, ptrans_A
E0 = _laduj("e0_audyt", os.path.join(SEPD, "e0_audit_labels.py"))  # odtworz()

SMOKE = os.environ.get("SMOKE") == "1"
OUTD = os.path.join(TU, "smoke") if SMOKE else TU
CZ = os.path.join(OUTD, "parts"); os.makedirs(CZ, exist_ok=True)
LOGF = open(os.path.join(OUTD, "compute_map.log"), "a")
TOL = 1e-9
RODZINY = ["Horo", "Mixed", "MN_Horo", "Chess", "MN_Chess", "Tiles", "MN_Tiles", "Pyramid", "MN_Pyramid"]
KAW = 100


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True); LOGF.write(s + "\n"); LOGF.flush()


def zapisz_json(p, obj):
    json.dump(obj, open(p + ".tmp", "w"), indent=1); os.replace(p + ".tmp", p)


# ------------------------------------------------------------------ kryteria
def tn(M):
    return float(linalg.svdvals(M).sum())


def msqrt_inv(A):
    w, V = linalg.eigh((A + A.conj().T) / 2)
    return (V / np.sqrt(w)) @ V.conj().T


def fnf(r, it=5000, tol=1e-13):
    """Normal filter form: iterate r -> (A^{-1/2} x B^{-1/2}) r (...)^+ / Tr (like V3/window.py)."""
    r = r.copy()
    for _ in range(it):
        A, B = WS.marg(r)
        if max(abs(A - np.eye(3) / 3).max(), abs(B - np.eye(3) / 3).max()) < tol:
            break
        X = np.kron(msqrt_inv(A), msqrt_inv(B))
        r = X @ r @ X.conj().T; r /= np.trace(r).real
    A, B = WS.marg(r)
    return r, float(max(abs(A - np.eye(3) / 3).max(), abs(B - np.eye(3) / 3).max()))


def kryteria(r):
    r = np.asarray(r, complex); r = (r + r.conj().T) / 2
    R = T2.realign(r, 3, 3)
    ccnr = tn(R) - 1
    try:
        rf, dev = fnf(r)
        fv = tn(T2.realign(rf, 3, 3)) - 1 if np.all(np.isfinite(rf)) else np.nan
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        dev, fv = np.inf, np.nan
    RT = T2.realign(T2.ptrans_A(r, 3, 3), 3, 3)
    dG3 = float(np.real(np.trace(R @ R @ R)) - np.real(np.trace(RT @ RT @ RT)))
    rk = T2.ranga(r)
    if rk == 9:
        F, traf, ponow = 0.0, -1, False
    else:
        F, rk2, traf = T2.luka_F(r, n_start=40, seed=0)
        assert rk2 == rk
        ponow = TOL < F < 1e-6
        if ponow:
            F, _, traf = T2.luka_F(r, n_start=400, seed=1, it_max=5000)
    return dict(ccnr=float(ccnr), fnf=float(fv), fnf_dev=float(dev), dG3=dG3, F=float(F), rank=int(rk),
                traf=int(traf), ponow=bool(ponow))


# ------------------------------------------------------------------ reconstruction of positions
def stany():
    Z = np.load(os.path.join(SEPD, "dataset.npz"), allow_pickle=True)
    X, y, fam, cert = Z["X"], Z["y"], Z["fam"].astype(str), Z["cert"]
    st = E0.odtworz()
    # Pyramid: logic e2_zbior.buduj_pyramid (seed [2929, 99])
    rng = np.random.default_rng([2929, 99]); r0 = WS.pyramid(); A, B = WS.marg(r0)
    st["Pyramid"] = [WS.szum(r0, e) for e in np.linspace(0, 0.05, 100)]
    st["MN_Pyramid"] = []
    for _ in range(200):
        t = rng.uniform(0.005, 0.08); st["MN_Pyramid"].append((1 - t) * r0 + t * np.kron(A, B))
    wyn = {}
    for f in RODZINY:
        sel = np.where((fam == f) & (y == 1))[0]
        assert len(sel) == len(st[f]), (f, len(sel), len(st[f]))
        keep = cert[sel]
        rs = [st[f][i] for i in np.where(keep)[0]]
        Xc = X[sel[keep]]
        dmax = float(np.abs(np.array([WS.cechy(r) for r in rs]) - Xc).max())
        log(f"{f:10s}: {len(sel)} stations, with certificate {keep.sum()}, max|features - set| = {dmax:.2e}")
        assert dmax < 1e-8, f
        wyn[f] = rs
    return wyn


def klasyfikator():
    G = json.load(open(os.path.join(GRUP, "group_split.json")))
    J = json.load(open(os.path.join(GRUP, "fig1g_quality.json")))["rodziny"]
    out = {}
    for f in RODZINY:
        v = [G[f"G1_{s}"]["rodziny"][f] for s in (42, 0, 1, 2, 7) if f in G[f"G1_{s}"]["rodziny"]]
        k, n = sum(x[0] for x in v), sum(x[2] for x in v)
        assert n == J[f]["n"] and abs(k / n - J[f]["zeroFP"]) < 1e-12, f
        out[f] = dict(k=int(k), n=int(n))
    return out


if __name__ == "__main__":
    log("=== start", "SMOKE" if SMOKE else "pelny", "===")
    S = stany()
    if SMOKE:
        S = {f: v[:6] for f, v in S.items()}
    with Pool(24) as pool:
        for f in RODZINY:
            for k in range(0, len(S[f]), KAW):
                p = os.path.join(CZ, f"{f}_{k // KAW:03d}.json")
                if os.path.exists(p):
                    continue
                t0 = time.time()
                res = pool.map(kryteria, S[f][k:k + KAW], chunksize=1)
                zapisz_json(p, res)
                log(f"{f} piece {k // KAW}: {len(res)} stations, {time.time() - t0:.1f} s")
    KOL = ["ccnr", "fnf", "dG3", "F", "klas"]
    kl = klasyfikator()
    mapa = {"kolumny": KOL, "rodziny": RODZINY, "tol": TOL, "komorki": {}, "diagnostyka": {}}
    for f in RODZINY:
        res = []
        for k in range(0, len(S[f]), KAW):
            res += json.load(open(os.path.join(CZ, f"{f}_{k // KAW:03d}.json")))
        assert len(res) == len(S[f]), f
        a = {key: np.array([r[key] for r in res]) for key in res[0]}
        conv = a["fnf_dev"] < 1e-8
        det = {"ccnr": a["ccnr"] > TOL,
               "fnf": conv & (np.nan_to_num(a["fnf"], nan=-1) > TOL),
               "dG3": np.abs(a["dG3"]) > TOL,
               "F": a["F"] > TOL}
        n = len(res)
        mapa["komorki"][f] = {c: {"k": int(det[c].sum()), "n": n} for c in det}
        mapa["komorki"][f]["klas"] = kl[f]
        mapa["diagnostyka"][f] = dict(
            n=n, fnf_niezbiezne=int((~conv).sum()), rank_hist={int(u): int(c) for u, c in zip(*np.unique(a["rank"], return_counts=True))},
            ccnr_max=float(a["ccnr"].max()), fnf_max=float(np.nanmax(a["fnf"])) if np.isfinite(a["fnf"]).any() else None,
            absdG3_min=float(np.abs(a["dG3"]).min()), absdG3_max=float(np.abs(a["dG3"]).max()),
            F_min_nonzero=float(a["F"][a["F"] > 0].min()) if (a["F"] > 0).any() else 0.0,
            F_max=float(a["F"].max()), F_ponowione=int(a["ponow"].sum()),
            F_szara_strefa=int(((a["F"] > TOL) & (a["F"] < 1e-6)).sum()),
            dG3_szara_strefa=int(((np.abs(a["dG3"]) > TOL) & (np.abs(a["dG3"]) < 1e-6)).sum()),
            ccnr_szara_strefa=int((np.abs(a["ccnr"]) < 1e-6).sum()),
            fnf_szara_strefa=int((np.abs(np.nan_to_num(a["fnf"], nan=1)) < 1e-6).sum()))
        c = mapa["komorki"][f]
        log(f"{f:10s} n={n:5d} " + " ".join(f"{x}={100 * c[x]['k'] / c[x]['n']:5.1f}%" for x in KOL)
            + f"  diag={mapa['diagnostyka'][f]}")
    zapisz_json(os.path.join(OUTD, "map.json"), mapa)
    K = np.array([[mapa["komorki"][f][c]["k"] for c in KOL] for f in RODZINY])
    N = np.array([[mapa["komorki"][f][c]["n"] for c in KOL] for f in RODZINY])
    np.savez(os.path.join(OUTD, "map.npz"), k=K, n=N, rodziny=np.array(RODZINY), kolumny=np.array(KOL))
    log("=== completed ===")
