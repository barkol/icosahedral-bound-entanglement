"""See-saw: --measure rob (DPS k=2 white-noise tolerance), dist (trace distance to DPS_2 = lower bound to SEP),\nccnr (||R||_1). Restorable: ckpt_<measure>_<dims>.json + .npz (state after each restart)."""
import argparse, os, sys, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib_opt import *  # noqa
from states import tiles, pyramid, horodecki33, horodecki24, chess, check_state

ap = argparse.ArgumentParser()
ap.add_argument("--miara", required=True, choices=["rob", "dist", "ccnr"])
ap.add_argument("--dims", required=True, choices=["33", "24"])
ap.add_argument("--losowe", type=int, default=20)
ap.add_argument("--iter", type=int, default=40)
ap.add_argument("--seedy", default="std", choices=["std", "losW", "ccnr"])
ap.add_argument("--n", type=int, default=30)
a = ap.parse_args()
dA, dB = (3, 3) if a.dims == "33" else (2, 4)
TU = os.path.dirname(os.path.abspath(__file__))
SUF = "" if a.seedy == "std" else "_" + a.seedy
CK = os.path.join(TU, f"ckpt_{a.miara}_{a.dims}{SUF}")
LOG = open(os.path.join(TU, f"log_{a.miara}_{a.dims}{SUF}.log"), "a")


def log(*x):
    s = time.strftime("%H:%M:%S ") + " ".join(map(str, x)); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def seeds():
    out = []
    if a.seedy == "losW":
        # random seeds entangled: mixture of known BE state (or random chessboard) with random
        # extreme PPT state; q reduced until DPS confirms entanglement
        def g(i):
            def f(_):
                rng = np.random.default_rng(20000 + i)
                if a.dims == "33":
                    if i % 2 == 0:
                        while True:
                            p = rng.uniform(0.3, 4, 6) * rng.choice([-1, 1], 6)
                            base = chess(*p)
                            if abs(p[4] * p[5] - p[0] * p[1]) > 0.3: break
                    else:
                        base = [tiles()[0], pyramid()[0], horodecki33(rng.uniform(.1, .9))][i % 3]
                else:
                    base = horodecki24(rng.uniform(0.05, 0.95))
                U = [np.linalg.qr(rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d)))[0] for d in (dA, dB)]
                base = np.kron(*U) @ base @ np.kron(*U).conj().T
                q = rng.uniform(0.2, 0.7)
                y = random_ppt_extreme(dA, dB, rng)
                for _ in range(30):
                    rho = clean_state((1 - q) * base + q * y, dA, dB)
                    if dps_robustness(rho, dA, dB)[0] > 1e-4:
                        return rho
                    q *= 0.7
                return clean_state(base, dA, dB)
            return f
        return [(f"losW{i}", g(i)) for i in range(a.n)]
    if a.seedy == "ccnr":
        z = np.load(os.path.join(TU, "ckpt_ccnr_33.npz"))
        return [(f"ccnr_{k}", (lambda k: lambda _: clean_state(z[k], 3, 3))(k)) for k in z.files]
    if a.dims == "33":
        out += [("tiles", lambda r: tiles()[0]), ("pyramid", lambda r: pyramid()[0])]
        out += [(f"horo_a{x}", (lambda x: lambda r: horodecki33(x))(x)) for x in (0.2, 0.5, 0.8)]
        out += [(f"chess_{i}", (lambda p: lambda r: chess(*p))(p)) for i, p in
                enumerate([(1, 2, 3, 1, 1, 3), (2, 1, 1, 3, 1, 1), (1, 1, 2, 2, 1, 3)])]
    else:
        out += [(f"horo24_b{x}", (lambda x: lambda r: horodecki24(x))(x)) for x in (0.1, 0.3, 0.5, 0.7, 0.9)]
    out += [(f"los_c{i}", (lambda i: lambda r: random_ppt_extreme(dA, dB, np.random.default_rng(1000 + i)))(i))
            for i in range(a.losowe)]
    out += [(f"los_r{i}", (lambda i: lambda r: random_ppt_extreme(dA, dB, np.random.default_rng(5000 + i), real=True))(i))
            for i in range(a.losowe // 2)]
    return out


def value_and_step(rho):
    if a.miara == "rob":
        t, W = dps_robustness(rho, dA, dB)
        if t <= 1e-6:
            return t, None
        return t, ppt_min_linear(validated_witness(W, dA, dB), dA, dB)
    if a.miara == "dist":
        D, W = dps_trace_distance(rho, dA, dB)
        if D <= 1e-7:
            return D, None
        return D, ppt_min_linear(validated_witness(-W, dA, dB), dA, dB)
    v = sv(rho, dA, dB).sum()
    return v, ccnr_step(rho, dA, dB)


ck = json.load(open(CK + ".json")) if os.path.exists(CK + ".json") else {}
st = dict(np.load(CK + ".npz")) if os.path.exists(CK + ".npz") else {}
for name, gen in seeds():
    if name in ck:
        continue
    rho = gen(None)
    check_state(rho, dA, dB, name)
    hist, best, best_rho = [], -np.inf, rho
    for it in range(a.iter):
        v, nxt = value_and_step(rho)
        hist.append(v)
        if v > best:
            best, best_rho = v, rho
        if nxt is None or (it > 2 and hist[-1] - hist[-3] < 1e-6):
            break
        rho = nxt
    ck[name] = dict(best=float(best), hist=[float(x) for x in hist])
    st[name] = best_rho
    atomic_npz(CK + ".npz", **st)
    atomic_json(CK + ".json", ck)
    log(name, "start %.5f -> best %.5f (%d it)" % (hist[0], best, len(hist)))
log("KONIEC", max(ck.items(), key=lambda kv: kv[1]["best"]))
