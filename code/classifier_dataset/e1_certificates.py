"""Stage 1: thresholds of white noise for seed states.
e_DPS: below strictly entangled (DPS k=2).  e_sep: from this threshold strictly separable (Gilbert + GB sphere).
Seeds Tiles/Horodecki/chessboard give "hard negatives" for SEP classification; Pyramid only for testing.
Result: certificates.json (record after each task; resume skips completed)."""
import os, numpy as np
from multiprocessing import Pool
from common import *

OUT = os.path.join(TU, "certificates.json")
log = Log("e1_certificates.log")
NIT = 3000 if SMOKE else 60000
NASIONA = {"Tiles": tiles(), "Pyramid": pyramid()}
for a in (0.1, 0.3, 0.5, 0.7, 0.9):
    NASIONA[f"Horo_{a}"] = horodecki(a)
for p in ((2, 3, 1, 2, 1, 3), (3, 1, 2, 1, 2, 1), (1, 2, 3, 1, 2, 2), (4, 1, 1, 3, 3, 2)):
    NASIONA["Chess_" + "".join(map(str, p))] = chess(p)
if SMOKE:
    NASIONA = {k: NASIONA[k] for k in ("Tiles", "Horo_0.5")}
for k, r in NASIONA.items():
    straznik_stanu(r, k)


def zadanie(arg):
    nazwa, e_dps, delta = arg
    e0 = min(e_dps + delta, 0.99)
    w = eps_certyfikat(NASIONA[nazwa], e0, NIT, np.random.default_rng([sorted(NASIONA).index(nazwa), int(delta * 1e4)]))
    return nazwa, delta, w


if __name__ == "__main__":
    wyn = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for k in NASIONA:
        wyn.setdefault(k, {})
        if "e_dps" not in wyn[k]:
            wyn[k]["e_dps"] = dps_eps_min(NASIONA[k]); zapisz_json(OUT, wyn)
            log(f"{k}: e_DPS = {wyn[k]['e_dps']:.4f}")
    zad = [(k, wyn[k]["e_dps"], dl) for k in NASIONA for dl in (0.01, 0.03)
           if f"gilbert_{dl}" not in wyn[k]]
    log(f"Gilbert tasks to do: {len(zad)} (NIT={NIT})")
    with Pool(min(len(zad), 24) or 1) as p:
        for i, (k, dl, w) in enumerate(p.imap_unordered(zadanie, zad), 1):
            wyn[k][f"gilbert_{dl}"] = w
            wyn[k]["e_sep"] = min(v["e_sep"] for kk, v in wyn[k].items() if kk.startswith("gilbert_"))
            zapisz_json(OUT, wyn)
            log(f"[{i}/{len(zad)}] {k} delta={dl}: d={w['d']:.2e} -> e_sep={w['e_sep']:.4f}")
    for k in NASIONA:
        assert wyn[k]["e_sep"] > wyn[k]["e_dps"], (k, "e_sep <= e_dps: certificate inconsistency")
        log(f"{k:18s} entangled e < {wyn[k]['e_dps']:.4f} | separable e >= {wyn[k]['e_sep']:.4f}")
    log("=== etap 1 gotowy ===")
