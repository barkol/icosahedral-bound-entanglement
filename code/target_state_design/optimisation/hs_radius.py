"""Radius of Hilbert-Schmidt ball around rho where every state is PPT and violates CCNR (as in Sentis et al., Quantum 2, 113 (2018)).
Lower bound: for ||Delta||_2 <= r: lambda(rho^G + Delta^G) >= lambda_min(rho^G) - r, ||R(rho+Delta)||_1 >= ||R(rho)||_1 - sqrt(n) r.
Variant 'full': also rho >= r I (full ball physicality, Sentis definition); 'ppt': only PPT + CCNR.
See-saw: for fixed isometries A, B with SVD: max r with rho >= r_f I, rho^G >= r I, Re Tr(A^+ R(rho) B) >= 1 + sqrt(n) r (SDP)."""
import argparse, os, sys, time, warnings
import numpy as np, cvxpy as cp
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib_opt import *  # noqa
from states import tiles, pyramid

ap = argparse.ArgumentParser(); ap.add_argument("--dims", choices=["33", "44"], required=True)
ap.add_argument("--wariant", choices=["pelny", "ppt", "sentis"], required=True); a = ap.parse_args()
dA, dB = (3, 3) if a.dims == "33" else (4, 4); d = dA * dB; n = min(dA * dA, dB * dB)
TU = os.path.dirname(os.path.abspath(__file__)); CK = os.path.join(TU, f"ckpt_hs_{a.dims}_{a.wariant}")
LOG = open(os.path.join(TU, f"log_hs_{a.dims}_{a.wariant}.log"), "a")
def log(*x):
    s = time.strftime("%H:%M:%S ") + " ".join(map(str, x)); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

def radius(rho):
    lp = np.linalg.eigvalsh(pt_A(rho, dA, dB)).min(); l = np.linalg.eigvalsh(rho).min()
    c = (sv(rho, dA, dB).sum() - 1) / np.sqrt(n)
    if a.wariant == "sentis":       # exactly equation (6a,6b) Sentis et al.: lambda_min(G) >= r sqrt((D-1)/D)
        return min(lp / np.sqrt((d - 1) / d), c)
    return min(lp, c, l) if a.wariant == "pelny" else min(lp, c)

def step(rho):
    R = realign(rho, dA, dB); A, s, Bh = np.linalg.svd(R, full_matrices=False)
    C = unrealign((Bh.conj().T @ A.conj().T).T, dA, dB)
    r = cp.Variable((d, d), hermitian=True); t = cp.Variable()
    lin = cp.real(cp.sum(cp.multiply(C, r)))
    cons = [cp.real(cp.trace(r)) == 1, cp.partial_transpose(r, [dA, dB], axis=0) >> (np.sqrt((d - 1) / d) if a.wariant == "sentis" else 1) * t * np.eye(d), lin >= 1 + np.sqrt(n) * t]
    cons.append(r >> (t * np.eye(d) if a.wariant == "pelny" else 0 * np.eye(d)))
    pr = cp.Problem(cp.Maximize(t), cons); pr.solve(**MOSEK)
    assert pr.status in ("optimal", "optimal_inaccurate"), pr.status
    x = np.array(r.value); x = (x + x.conj().T) / 2
    return x / np.trace(x).real

seeds = [("tiles", tiles()[0]), ("pyramid", pyramid()[0]), ("ikosaedr", ikosaedr())] if a.dims == "33" else \
        [("emb_ikosaedr", embed(ikosaedr(), 3, 3, 4, 4))]
z = np.load(os.path.join(TU, f"ckpt_ccnrdelta_{a.dims}.npz"))
seeds += [("ccnrdelta:" + k, z[k]) for k in z.files if k.split("|")[1] in ("kont_prev", "los1", "los0", "ccnr_los_c3")][:10]
seeds += [(f"los{i}", random_ppt_extreme(dA, dB, np.random.default_rng(9100 + i))) for i in range(6)]
ck = json.load(open(CK + ".json")) if os.path.exists(CK + ".json") else {}
st = dict(np.load(CK + ".npz")) if os.path.exists(CK + ".npz") else {}
for name, rho in seeds:
    if name in ck: continue
    hist = [radius(rho)]; best, br = hist[0], rho
    for it in range(40):
        rho = step(rho); v = radius(rho); hist.append(v)
        if v > best: best, br = v, rho
        if it > 3 and hist[-1] - hist[-4] < 1e-7: break
    ck[name] = dict(best=float(best), it=len(hist), S1=float(sv(br, dA, dB).sum()),
                    lmin=float(np.linalg.eigvalsh(br).min()), lmin_PT=float(np.linalg.eigvalsh(pt_A(br, dA, dB)).min()))
    st[name] = br; atomic_npz(CK + ".npz", **st); atomic_json(CK + ".json", ck)
    log(name, "r %.5f -> %.5f" % (hist[0], best), ck[name])
log("KONIEC", max(ck.items(), key=lambda kv: kv[1]["best"]))
