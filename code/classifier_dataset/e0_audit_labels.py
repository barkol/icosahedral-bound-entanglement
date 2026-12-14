"""Stage 0: audit of BE labels in the 13,600 dataset from the work.
Reproduces bin/build_v3_with_mn.py (same seed 42, same random order), checks that the features
agree with the recorded dataset line by line, and for noisy families computes DPS (k=2):
state is strictly entangled when there is no PPT extension (e_min > 0).
Horodecki and chessboard without noise are analytically entangled (not counted).
Result: audit_labels.npz; parts after each family in parts/audit_*.npz."""
import os, numpy as np
from multiprocessing import Pool
from scipy import linalg as sla
from common import *

log = Log("e0_audit_labels.log")
CZ = os.path.join(TU, "parts"); os.makedirs(CZ, exist_ok=True)


def mn(r, t):
    A, B = marg(r)
    return (1 - t) * r + t * np.kron(A, B)


def odtworz():
    """Copy of logic from bin/build_v3_with_mn.py (only BE states)."""
    rng = np.random.default_rng(42)
    st = {"Horo": [], "MN_Horo": [], "Chess": [], "MN_Chess": [], "Tiles": [], "MN_Tiles": [], "Mixed": []}
    for a in np.linspace(0.01, 0.99, 2000):
        st["Horo"].append(horodecki(a))
    for _ in range(1000):
        a = rng.uniform(0.01, 0.99); t = rng.uniform(0.01, 0.20)
        st["MN_Horo"].append(mn(horodecki(a), t))
    pula = []
    for i in [1, 2, 3, 4]:
        for j in [1, 2, 3]:
            for k in [1, 2, 3, 4]:
                for l in [1, 2, 3]:
                    for p in [1, 2, 3]:
                        for q in [1, 2, 3]:
                            if p * q != i * j:
                                try:
                                    r = sgen.chessboard_3x3(i + 0j, j + 0j, k + 0j, l + 0j, p + 0j, q + 0j)
                                    if np.allclose(r, r.conj().T) and np.all(sla.eigvalsh(r) > -1e-10):
                                        pula.append(r)
                                except Exception:
                                    pass
    idx = rng.choice(len(pula), 2000, replace=len(pula) < 2000)
    st["Chess"] = [pula[i] for i in idx]
    for _ in range(1000):
        ci = rng.integers(len(pula)); t = rng.uniform(0.01, 0.15)
        st["MN_Chess"].append(mn(pula[ci], t))
    rt = tiles()
    st["Tiles"] = [szum(rt, e) for e in np.linspace(0, 0.05, 100)]
    for _ in range(200):
        st["MN_Tiles"].append(mn(rt, rng.uniform(0.005, 0.08)))
    for _ in range(500):
        a = rng.uniform(0.01, 0.99); e = rng.uniform(0.005, 0.04)
        st["Mixed"].append(szum(horodecki(a), e))
    return st


def dps_jeden(r):
    return dps_eps_min(np.asarray(r))


if __name__ == "__main__":
    P = np.load(os.path.join(REPO, "classifier_dataset/original_dataset/be_dataset_v3_with_Ck.npz"), allow_pickle=True)
    X, fam = P["X"], P["fam"].astype(str)
    st = odtworz()
    for f, rs in st.items():
        Xf = X[fam == f]
        assert len(Xf) == len(rs), (f, len(Xf), len(rs))
        dmax = np.abs(np.array([cechy(r) for r in rs]) - Xf).max()
        log(f"{f:9s}: reconstructed {len(rs)} states, max |features - set| = {dmax:.2e}")
        assert dmax < 1e-8, f"reconstruction {f} inconsistent with dataset"
    rodziny = ["Tiles", "MN_Tiles", "Mixed", "MN_Horo", "MN_Chess"]
    if SMOKE:
        st = {f: st[f][:24] for f in rodziny}
    for f in rodziny:
        plik = os.path.join(CZ, f"audit_{f}.npz")
        if os.path.exists(plik):
            continue
        with Pool(24) as p:
            e = np.array(p.map(dps_jeden, st[f], chunksize=4))
        zapisz_npz(plik, e_min=e)
        cert = e > 1e-6
        log(f"{f:9s}: DPS certifies entanglement for {cert.sum()}/{len(e)}  (e_min: min {e.min():.2e}, median {np.median(e):.3f})")
    wyn = {f: np.load(os.path.join(CZ, f"audit_{f}.npz"))["e_min"] for f in rodziny}
    zapisz_npz(os.path.join(TU, "audit_labels.npz"), **wyn)
    log("=== etap 0 gotowy ===")
