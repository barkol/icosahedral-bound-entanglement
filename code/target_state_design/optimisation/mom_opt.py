"""Frank-Wolfe over PPT set (3x3) for objective lb(rho) = lower bound ||R||_1 from (S2,S4) or (S2,S4,S6).
Gradient from envelope theorem: d lb = sum_k lam_k dS_k, dS_2m/dR = 2m (R R^+)^(m-1) R.
lb > 1 => CCNR violated => PPT state collapsed (certificate independent of optimization). Recoverable."""
import argparse, os, sys, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib_opt import *  # noqa
from lib_mom import lb24, lb246, multipliers
from states import tiles, pyramid, check_state

ap = argparse.ArgumentParser(); ap.add_argument("--obj", choices=["24", "246"], required=True)
ap.add_argument("--iter", type=int, default=60); a = ap.parse_args()
dA = dB = 3; n = 9; ks = (2, 4) if a.obj == "24" else (2, 4, 6)
TU = os.path.dirname(os.path.abspath(__file__)); CK = os.path.join(TU, f"ckpt_mom{a.obj}")
LOG = open(os.path.join(TU, f"log_mom{a.obj}.log"), "a")
def log(*x):
    s = time.strftime("%H:%M:%S ") + " ".join(map(str, x)); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

def lb(rho):
    s = sv(rho, 3, 3); p = {k: float((s ** k).sum()) for k in (2, 4, 6)}
    return lb24(p[2], p[4], n) if a.obj == "24" else lb246(p[2], p[4], p[6], n, starts=4)

def grad(rho, arg):
    lam = multipliers(arg, ks); R = realign(rho, 3, 3); RR = R @ R.conj().T
    G = sum(l * k * np.linalg.matrix_power(RR, k // 2 - 1) @ R for l, k in zip(lam, ks))
    return unrealign(G, 3, 3)

def seeds():
    out = [("tiles", tiles()[0]), ("pyramid", pyramid()[0])]
    for f in ("ckpt_ccnr_33.npz", "ckpt_rob_33.npz", "ckpt_dist_33.npz", "ckpt_rob_33_randW.npz", "ckpt_dist_33_randW.npz"):
        p = os.path.join(TU, f)
        if os.path.exists(p):
            z = np.load(p)
            for k in z.files[:12]:
                out.append((f[5:-4] + ":" + k, clean_state(z[k], 3, 3)))
    return out

ck = json.load(open(CK + ".json")) if os.path.exists(CK + ".json") else {}
st = dict(np.load(CK + ".npz")) if os.path.exists(CK + ".npz") else {}
for name, rho in seeds():
    if name in ck: continue
    check_state(rho, 3, 3, name)
    v, arg = lb(rho); hist = [v]
    for it in range(a.iter):
        G = grad(rho, arg)
        K = G.conj().T; K = (K + K.conj().T) / 2
        y = ppt_min_linear(-K, 3, 3)
        bestv, bestr, bestarg = v, None, None
        for g in [2.0 ** -j for j in range(0, 12)]:
            r2 = clean_state((1 - g) * rho + g * y, 3, 3); v2, a2 = lb(r2)
            if v2 > bestv + 1e-9: bestv, bestr, bestarg = v2, r2, a2
        if bestr is None: break
        rho, v, arg = bestr, bestv, bestarg; hist.append(v)
    ck[name] = dict(start=hist[0], best=v, it=len(hist)); st[name] = rho
    atomic_npz(CK + ".npz", **st); atomic_json(CK + ".json", ck)
    log(name, "%.5f -> %.5f (%d)" % (hist[0], v, len(hist)))
log("KONIEC", max(ck.items(), key=lambda kv: kv[1]["best"]))
