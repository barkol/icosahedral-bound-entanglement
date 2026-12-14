"""Stage 0d: DPS k=3 for ALL BE states from the work without certificate at k=2 (stage 0).
e_min > 1e-6 => strictly entangled. Parts by family in parts/audit_k3_*.npz (resume skips completed)."""
import os, numpy as np
from multiprocessing import Pool
from common import *
from e0_audit_labels import odtworz

log = Log("e0d_dps_k3_all.log")
CZ = os.path.join(TU, "parts")


def jeden(r):
    return dps_eps_min(np.asarray(r), k=3)


if __name__ == "__main__":
    AU = np.load(os.path.join(TU, "audit_labels.npz")); st = odtworz()
    for f in ("Mixed", "MN_Horo", "MN_Chess"):
        plik = os.path.join(CZ, f"audit_k3_{f}.npz")
        if os.path.exists(plik):
            continue
        idx = np.where(AU[f] <= 1e-6)[0]
        if SMOKE: idx = idx[:8]
        t0 = time.time()
        with Pool(24) as p:
            e = np.array(p.map(jeden, [st[f][i] for i in idx], chunksize=2))
        zapisz_npz(plik, idx=idx, e_min_k3=e)
        log(f"{f:9s}: without certification k=2: {len(idx)}; DPS k=3 certifies entanglement: {(e > 1e-6).sum()}  ({time.time()-t0:.0f} s)")
    s = sum(len(np.load(os.path.join(CZ, f"audit_k3_{f}.npz"))["idx"]) for f in ("Mixed", "MN_Horo", "MN_Chess"))
    c = sum((np.load(os.path.join(CZ, f"audit_k3_{f}.npz"))["e_min_k3"] > 1e-6).sum() for f in ("Mixed", "MN_Horo", "MN_Chess"))
    log(f"TOTAL: {c}/{s} states without certification k=2 have certification at k=3")
    log("=== etap 0d gotowy ===")
