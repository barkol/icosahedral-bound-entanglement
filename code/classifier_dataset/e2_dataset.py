"""Phase 2: dataset with extended SEP class and BE class extended with Pyramid.
BE  = 6800 BE sites from the work (features directly from the 13,600 set) + Pyramid (100 white noise eps<=0.05,
      200 MN t in [0.005,0.08], as Tiles/MN_Tiles in the work).
SEP = 8 generators (below). Each generator is saved separately to czesci/ (resume skips completed).
Result: dataset.npz (X, y, fam, par), where par = noise parameter for noisy families (otherwise NaN)."""
import os, numpy as np
from common import *

log = Log("e2_dataset.log")
CZ = os.path.join(TU, "parts"); os.makedirs(CZ, exist_ok=True)
OUT = os.path.join(TU, "dataset.npz")
CERT = json.load(open(os.path.join(TU, "certificates.json")))
N = 40 if SMOKE else 1000


def log_uniform_int(rng, lo, hi):
    return int(np.exp(rng.uniform(np.log(lo), np.log(hi + 1))))


def gen_sep5(rng):            # generator z pracy (n_terms = 5)
    return sgen.random_separable(3, 3, n_terms=5, rng=rng), np.nan


def gen_sepN(rng):            # entangled mixtures 1..100 components
    return mieszanina_produktow(rng, log_uniform_int(rng, 1, 100)), np.nan


def gen_sepReal(rng):         # real mixtures 1..50 components
    return mieszanina_produktow(rng, log_uniform_int(rng, 1, 50), rzecz=True).real + 0j, np.nan


def gen_sepSzum(rng):         # separable mixture + I/9 impurity
    lam = rng.uniform(0, 1)
    return szum(mieszanina_produktow(rng, log_uniform_int(rng, 1, 100)), lam), lam


def gen_prodMieszany(rng):    # rho_A (x) rho_B, random margin orders
    return np.kron(los_stan_1(rng), los_stan_1(rng)), np.nan


def gen_klasKorel(rng):       # sum p_ij |a_i b_j><a_i b_j|, local orthonormal bases, random carrier
    UA, UB = los_unitarna(rng), los_unitarna(rng)
    k = int(rng.integers(1, 10))
    idx = rng.choice(9, k, replace=False)
    p = np.zeros(9); p[idx] = rng.dirichlet(np.ones(k))
    U = np.kron(UA, UB)
    return U @ np.diag(p) @ U.conj().T, np.nan


def gen_kulaGB(rng):          # random state in Gurvits-Barnum sphere
    X = rng.standard_normal((D, D)) + 1j * rng.standard_normal((D, D)); X = X + X.conj().T
    X -= np.trace(X) / D * np.eye(D)
    return np.eye(D) / D + rng.uniform(0, 1) * R_GB * X / np.linalg.norm(X), np.nan


NASIONA = {"Tiles": tiles(), "Pyramid": pyramid()}
for a in (0.1, 0.3, 0.5, 0.7, 0.9):
    NASIONA[f"Horo_{a}"] = horodecki(a)
for p in ((2, 3, 1, 2, 1, 3), (3, 1, 2, 1, 2, 1), (1, 2, 3, 1, 2, 2), (4, 1, 1, 3, 3, 2)):
    NASIONA["Chess_" + "".join(map(str, p))] = chess(p)
NASIONA = {k: v for k, v in NASIONA.items() if k in CERT}


def gen_BEszumSep(rng):       # hard negatives: noise(seed, e), e >= e_sep (strictly separable)
    k = sorted(NASIONA)[int(rng.integers(len(NASIONA)))]
    e = rng.uniform(CERT[k]["e_sep"], 1)
    return szum(NASIONA[k], e), e


GEN = {"sep5": gen_sep5, "sepN": gen_sepN, "sepReal": gen_sepReal, "sepSzum": gen_sepSzum,
       "prodMieszany": gen_prodMieszany, "klasKorel": gen_klasKorel, "kulaGB": gen_kulaGB,
       "BEszumSep": gen_BEszumSep}


def buduj(nazwa, fn, n, ziarno):
    f = os.path.join(CZ, f"sep_{nazwa}.npz")
    if os.path.exists(f):
        return
    rng = np.random.default_rng([2929, ziarno])
    X, par, pod = [], [], []
    for i in range(n):
        r, pp = fn(rng)
        straznik_stanu(r, f"{nazwa}#{i}")
        X.append(cechy(r)); par.append(pp)
        if nazwa == "BEszumSep":
            pod.append([k for k, v in NASIONA.items() if np.allclose(szum(v, pp), r)][0])
    zapisz_npz(f, X=np.array(X), par=np.array(par), pod=np.array(pod if pod else [nazwa] * n))
    log(f"SEP {nazwa}: {n} stations, S1 [{np.min(np.array(X)[:,0]):.3f}, {np.max(np.array(X)[:,0]):.3f}]")


def buduj_pyramid():
    f = os.path.join(CZ, "be_Pyramid.npz")
    if os.path.exists(f):
        return
    rng = np.random.default_rng([2929, 99])
    r0 = pyramid(); A, B = marg(r0)
    X, par, fam = [], [], []
    for e in np.linspace(0, 0.05, 100):
        r = szum(r0, e); straznik_stanu(r, "Pyr"); X.append(cechy(r)); par.append(e); fam.append("Pyramid")
    for _ in range(200):
        t = rng.uniform(0.005, 0.08); r = (1 - t) * r0 + t * np.kron(A, B)
        straznik_stanu(r, "MN_Pyr"); X.append(cechy(r)); par.append(t); fam.append("MN_Pyramid")
    # check: ranges must lie within DPS certificate area
    assert 0.05 < CERT["Pyramid"]["e_dps"] if "Pyramid" in CERT else True
    zapisz_npz(f, X=np.array(X), par=np.array(par), fam=np.array(fam))
    log("BE Pyramid: 100 white noise + 200 MN")


if __name__ == "__main__":
    for i, (k, fn) in enumerate(GEN.items()):
        buduj(k, fn, N // 2 if k == "kulaGB" else N, i)
    buduj_pyramid()
    P = np.load(os.path.join(REPO, "classifier_dataset/original_dataset/be_dataset_v3_with_Ck.npz"), allow_pickle=True)
    assert list(P["feat_names"]) == NAZWY and P["X"].shape == (13600, 8)
    # check feature consistency with work: clean Tiles
    assert np.abs(P["X"][P["fam"] == "Tiles"] - np.array(cechy(tiles()))).max(axis=1).min() < 1e-12
    be = P["fam"] != "Sep"
    X = [P["X"][be]]; fam = [P["fam"][be].astype(str)]; par = [np.full(be.sum(), np.nan)]
    # certificate of entanglement (phase 0): Horo, Chess analytically; rest DPS e_min > 1e-6, in row order
    AU = np.load(os.path.join(TU, "audit_labels.npz"))
    cert0 = np.ones(be.sum(), bool)
    for f in AU.files:
        sel = fam[0] == f
        assert sel.sum() == len(AU[f]), f
        cert0[sel] = AU[f] > 1e-6
    cert = [cert0]
    b = np.load(os.path.join(CZ, "be_Pyramid.npz")); X.append(b["X"]); fam.append(b["fam"]); par.append(b["par"])
    cert.append(np.ones(len(b["X"]), bool))   # Pyramid: eps <= 0.05, t <= 0.08, wewnatrz certyfikatu DPS
    nbe = sum(len(x) for x in X)
    for k in GEN:
        s = np.load(os.path.join(CZ, f"sep_{k}.npz"))
        X.append(s["X"]); par.append(s["par"]); cert.append(np.ones(len(s["X"]), bool))
        fam.append(np.array([f"SEP_{k}" if k != "BEszumSep" else f"SEP_noise_{p}" for p in s["pod"]]))
    X = np.vstack(X); fam = np.concatenate(fam); par = np.concatenate(par); cert = np.concatenate(cert)
    y = np.r_[np.ones(nbe, int), np.zeros(len(X) - nbe, int)]
    assert np.isfinite(X).all()
    zapisz_npz(OUT, X=X, y=y, fam=fam, par=par, cert=cert, feat_names=np.array(NAZWY))
    log(f"zbior: {len(X)} sites, BE {y.sum()}, SEP {(y==0).sum()}")
    for f in np.unique(fam):
        log(f"   {f:22s} {np.sum(fam==f):5d}   z certyfikatem {np.sum(cert[fam==f]):5d}")
    log("=== etap 2 gotowy ===")
