"""Stage 0b: are BE states from the work WITHOUT DPS certificate actually separable?
Random sample (fixed seed) from MN_Horo, MN_Chess, Mixed without certificate. Strict separability certificate:
rho = (1-b) sigma + b omega, sigma = Gilbert(tau), tau = (rho - b I/9)/(1-b),
omega = I/9 + (1-b)(tau - sigma)/b; ||omega - I/9|| <= R_GB  =>  rho separable.
Result: e0b.json (record after each state; resume skips completed)."""
import os, numpy as np
from multiprocessing import Pool
from common import *
from e0_audit_labels import odtworz

log = Log("e0b_separable_labels.log")
OUT = os.path.join(TU, "e0b.json")
NIT = 2000 if SMOKE else 60000
ILE = {"MN_Horo": 16, "MN_Chess": 8, "Mixed": 8}


def zadanie(arg):
    f, i, r = arg
    wyn = {"rodzina": f, "i": int(i)}
    for b in (0.01, 0.03, 0.1):
        tau = (r - b * np.eye(D) / D) / (1 - b)
        sig = gilbert_sigma(tau, NIT, np.random.default_rng([7, int(i), int(b * 100)]))
        odl = float(np.linalg.norm((1 - b) * (tau - sig) / b))
        wyn[f"b{b}"] = odl
        if odl <= R_GB:
            wyn["SEPAROWALNY"] = True; wyn["b"] = b; break
    wyn.setdefault("SEPAROWALNY", False)
    return wyn


if __name__ == "__main__":
    AU = np.load(os.path.join(TU, "audit_labels.npz"))
    st = odtworz()
    rng = np.random.default_rng(2929)
    zad = []
    for f, n in ILE.items():
        bez = np.where(AU[f] <= 1e-6)[0]
        for i in rng.choice(bez, min(n, len(bez)), replace=False):
            zad.append((f, int(i), st[f][i]))
    wyn = json.load(open(OUT)) if os.path.exists(OUT) else []
    zrobione = {(w["rodzina"], w["i"]) for w in wyn}
    zad = [z for z in zad if (z[0], z[1]) not in zrobione]
    log(f"states to check: {len(zad)} (NIT={NIT})")
    with Pool(12) as p:
        for w in p.imap_unordered(zadanie, zad):
            wyn.append(w); zapisz_json(OUT, wyn)
            log(f"[{len(wyn)}] {w['rodzina']} #{w['i']}: separable={w['SEPAROWALNY']} "
                + str({k: round(v, 4) for k, v in w.items() if k.startswith('b0')}))
    for f in ILE:
        ww = [w for w in wyn if w["rodzina"] == f]
        log(f"{f}: strictly separable {sum(w['SEPAROWALNY'] for w in ww)}/{len(ww)} from sample states without entanglement certificate")
    log("=== etap 0b gotowy ===")
