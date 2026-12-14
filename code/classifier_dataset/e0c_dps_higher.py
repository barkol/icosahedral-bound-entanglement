"""Stage 0c: states from 0b without any certificate (DPS k=2 does not detect entanglement, Gilbert+GB does not
certify separability) -> DPS k=3 and k=4 (bosonic PPT extensions).
e_min > 0 for given k => strictly entangled. Result: e0c.json (record after each state, resume)."""
import os, numpy as np
from common import *
from e0_audit_labels import odtworz

log = Log("e0c_dps_higher.log")
OUT = os.path.join(TU, "e0c.json")
if __name__ == "__main__":
    nier = [w for w in json.load(open(os.path.join(TU, "e0b.json"))) if not w["SEPAROWALNY"]]
    wyn = json.load(open(OUT)) if os.path.exists(OUT) else {}
    st = odtworz()
    AU = np.load(os.path.join(TU, "audit_labels.npz"))
    log(f"nierozstrzygnietych w e0b.json: {len(nier)}")
    for w in nier:
        klucz = f"{w['rodzina']}#{w['i']}"
        r = st[w["rodzina"]][w["i"]]
        straznik_stanu(r, klucz)
        wyn.setdefault(klucz, {"e_min_k2_z_audytu": float(AU[w["rodzina"]][w["i"]])})
        for k in (3, 4):
            if f"k{k}" in wyn[klucz]:
                continue
            t0 = time.time(); e = dps_eps_min(r, k=k)
            wyn[klucz][f"k{k}"] = e; zapisz_json(OUT, wyn)
            log(f"{klucz}: DPS k={k}: e_min = {e:.3e} -> {'ENTANGLED' if e > 1e-6 else 'no certificate'} ({time.time()-t0:.1f} s)")
    log("=== etap 0c gotowy ===")
