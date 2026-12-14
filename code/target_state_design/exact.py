"""Exact calculation (without device noise) for candidates: ||R||_1, white noise thresholds (CCNR, moments), moment bounds lb24/lb246, Liu criterion, gap F / eps_cert, purity and Sigma_k. -> data/exact.json"""
import itertools, json, sys
import numpy as np
from scipy.optimize import brentq
sys.path.insert(0, ".")
from states import *
from moments_criteria import min_sigma1
from criterion_liu import terms, margin


def thr(fun, hi=0.5):
    if fun(0.0) <= 0:
        return 0.0
    return brentq(fun, 0.0, hi, xtol=1e-6) if fun(hi) < 0 else hi


def analiza(r, dA, dB):
    n = min(dA * dA, dB * dB)
    s = sv(r, dA, dB)
    S = {k: float((s ** k).sum()) for k in (1, 2, 4, 6)}
    o = dict(S1=S[1], purity=float(np.trace(r @ r).real), S4=S[4], S6=S[6], rank=int(np.sum(np.linalg.eigvalsh(r) > 1e-9)),
             ptmin=float(np.linalg.eigvalsh(pt_A(r, dA, dB)).min()))
    o["p_CCNR"] = thr(lambda p: sv(noise(r, p), dA, dB).sum() - 1)
    o["lb24"] = float(min_sigma1({2: S[2], 4: S[4]}, n, starts=60))
    o["lb246"] = float(min_sigma1({2: S[2], 4: S[4], 6: S[6]}, n, starts=60))
    if dA == dB == 3:
        o["liu_margin"] = float(margin(terms(r)))
        o["p_liu"] = thr(lambda p: margin(terms(noise(r, p))))
    return o


if __name__ == "__main__":
    out = {}
    out["tiles"] = analiza(tiles()[0], 3, 3)
    out["pyramid"] = analiza(pyramid()[0], 3, 3)
    for a in (0.2, 0.5, 0.8):
        out[f"horodecki33_a{a}"] = analiza(horodecki33(a), 3, 3)
    for b in (0.3, 0.7):
        out[f"horodecki24_b{b}"] = analiza(horodecki24(b), 2, 4)
    best = None
    for a, b, c, d in itertools.product(range(1, 5), repeat=4):
        for m, n in itertools.product(range(1, 4), repeat=2):
            if m * n == a * b:
                continue
            r = chess(a, b, c, d, m, n)
            if np.linalg.eigvalsh(pt_A(r, 3, 3)).min() < -1e-9:
                continue
            s1 = sv(r, 3, 3).sum()
            if best is None or s1 > best[0]:
                best = (s1, (a, b, c, d, m, n))
    out["chess_best"] = analiza(chess(*best[1]), 3, 3); out["chess_best"]["params"] = best[1]
    eps = json.load(open("data/eps_upb.json"))
    for k in ("tiles", "pyramid"):
        out[k]["F_gap"] = eps[k]["eps_numeric"]; out[k]["eps_cert_dps2"] = eps[k]["eps_dps_k2"]
        out[k]["p_UPBwitness"] = eps[k]["eps_dps_k2"] / (5 / 9)          # Tr[(P - eps) rho_p] = (1-p)(-eps) + p(5/9 - eps)
    for k, v in out.items():
        print(k, {kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in v.items()})
    json.dump(out, open("data/exact.json", "w"), indent=1)
