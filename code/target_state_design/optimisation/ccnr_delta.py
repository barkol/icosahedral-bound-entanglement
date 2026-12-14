"""(e)/(f): max ||R||_1 - 1 after rho with rho^{T_A} >= delta I (see-saw SVD <-> SDP), delta on grid, continuation after delta.
Resumable: ckpt_ccnrdelta_<dims>.json/.npz, key '<delta>|<seed>'."""
import argparse, os, sys, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib_opt import *  # noqa
from states import tiles, pyramid, horodecki33, horodecki24

ap = argparse.ArgumentParser(); ap.add_argument("--dims", choices=["33", "24", "44"], required=True)
ap.add_argument("--iter", type=int, default=60); ap.add_argument("--los", type=int, default=10); a = ap.parse_args()
dA, dB = {"33": (3, 3), "24": (2, 4), "44": (4, 4)}[a.dims]; d = dA * dB
DELTAS = [0.0, 0.002, 0.005, 0.01, 0.02, 0.03]
TU = os.path.dirname(os.path.abspath(__file__)); CK = os.path.join(TU, f"ckpt_ccnrdelta_{a.dims}")
LOG = open(os.path.join(TU, f"log_ccnrdelta_{a.dims}.log"), "a")
def log(*x):
    s = time.strftime("%H:%M:%S ") + " ".join(map(str, x)); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

def base_seeds():
    out = []
    if a.dims == "33":
        out += [("tiles", tiles()[0]), ("pyramid", pyramid()[0]), ("ikosaedr", ikosaedr()), ("horo0.5", horodecki33(.5))]
        z = np.load(os.path.join(TU, "ckpt_ccnr_33.npz")); out += [("ccnr_" + k, z[k]) for k in ("los_c19", "los_c3", "pyramid")]
    elif a.dims == "24":
        out += [(f"horo24_{b}", horodecki24(b)) for b in (0.2, 0.5, 0.8)]
    else:
        out += [("emb_ikosaedr", embed(ikosaedr(), 3, 3, 4, 4)), ("emb_tiles", embed(tiles()[0], 3, 3, 4, 4)),
                ("emb_ccnrbest", embed(np.load(os.path.join(TU, "ckpt_ccnr_33.npz"))["los_c19"], 3, 3, 4, 4))]
    out += [(f"los{i}", random_ppt_extreme(dA, dB, np.random.default_rng(7000 + i))) for i in range(a.los)]
    return out

ck = json.load(open(CK + ".json")) if os.path.exists(CK + ".json") else {}
st = dict(np.load(CK + ".npz")) if os.path.exists(CK + ".npz") else {}
seeds = base_seeds(); prev_best = None
for delta in DELTAS:
    sl = list(seeds) + ([("kont_prev", prev_best)] if prev_best is not None else [])
    for name, rho0 in sl:
        key = f"{delta}|{name}"
        if key in ck: continue
        rho = to_interior(rho0, dA, dB, delta); hist = []; best, best_r = -np.inf, rho
        for it in range(a.iter):
            v = sv(rho, dA, dB).sum(); hist.append(v)
            if v > best: best, best_r = v, rho
            if it > 3 and hist[-1] - hist[-4] < 1e-7: break
            rho = ccnr_step_delta(rho, dA, dB, delta)
        ck[key] = dict(delta=delta, best=float(best), it=len(hist),
                       lmin_PT=float(np.linalg.eigvalsh(pt_A(best_r, dA, dB)).min()), lmin=float(np.linalg.eigvalsh(best_r).min()))
        st[key] = best_r; atomic_npz(CK + ".npz", **st); atomic_json(CK + ".json", ck)
        log(key, "%.5f (%d it) lminPT %.4f" % (best, len(hist), ck[key]["lmin_PT"]))
    kk = max((k for k in ck if ck[k]["delta"] == delta), key=lambda k: ck[k]["best"])
    prev_best = st[kk]; log("DELTA", delta, "best", kk, ck[kk]["best"])
log("KONIEC")
