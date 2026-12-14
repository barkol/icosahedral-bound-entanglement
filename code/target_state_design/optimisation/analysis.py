"""Collects best states from checkpoints, computes all measures (a-d) + independent witness checks,
saves best_states.npz and results.json (resume: cache_analysis.json)."""
import glob, json, os, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib_opt import *  # noqa
from lib_mom import lb24, lb246
from states import tiles, pyramid, horodecki33, horodecki24, check_state

TU = os.path.dirname(os.path.abspath(__file__))


def product_min(W, dA, dB, starts=300, seed=1):
    """Independent check: min <ab|W|ab> over product vectors (alternating diagonalization)."""
    rng = np.random.default_rng(seed); T = W.reshape(dA, dB, dA, dB); best = np.inf
    for _ in range(starts):
        b = rng.standard_normal(dB) + 1j * rng.standard_normal(dB); b /= np.linalg.norm(b)
        for _ in range(60):
            Ma = np.einsum("j,ijkl,l->ik", b.conj(), T, b); w, U = np.linalg.eigh((Ma + Ma.conj().T) / 2); a = U[:, 0]
            Mb = np.einsum("i,ijkl,k->jl", a.conj(), T, a); w, U = np.linalg.eigh((Mb + Mb.conj().T) / 2); b = U[:, 0]
        best = min(best, w[0])
    return float(best)


def local_sym_dim(rho, dA, dB):
    """Dimension of local continuous symmetry Lie algebra: H = H_A x I + I x H_B (non-trivial) with [H, rho] = 0."""
    def gens(d):
        out = []
        for i in range(d):
            for j in range(i + 1, d):
                E = np.zeros((d, d), complex); E[i, j] = E[j, i] = 1; out.append(E)
                E = np.zeros((d, d), complex); E[i, j] = -1j; E[j, i] = 1j; out.append(E)
        for i in range(d - 1):
            E = np.zeros((d, d), complex); E[i, i] = 1; E[i + 1, i + 1] = -1; out.append(E)
        return out
    G = [np.kron(g, np.eye(dB)) for g in gens(dA)] + [np.kron(np.eye(dA), g) for g in gens(dB)]
    M = np.array([(g @ rho - rho @ g).ravel() for g in G]).T
    M = np.vstack([M.real, M.imag])
    s = np.linalg.svd(M, compute_uv=False)
    return int(np.sum(s < 1e-7 * max(1, s[0])))


def miary(rho, dA, dB):
    d = dA * dB
    out = {}
    t2B, W = dps_robustness(rho, dA, dB, 2, "B")
    t2A, _ = dps_robustness(rho, dA, dB, 2, "A")
    try:
        if d > 9 and os.environ.get("K3_44") != "1":
            raise RuntimeError("omitted for 4x4 (cost; separate run K3_44=1)")
        t3, _ = dps_robustness(rho, dA, dB, 3, "B" if dB <= 3 else "A")
    except Exception as e:  # 4x4, k=3 may be too large
        print("DPS k=3 not computed:", e); t3 = float("nan")
    Wp = validated_witness(W, dA, dB)
    out.update(p_DPS2_B=t2B, p_DPS2_A=t2A, p_DPS3=t3, p_wit=p_from_witness(Wp, rho),
               wit_product_min=product_min(Wp, dA, dB))
    D, W2 = dps_trace_distance(rho, dA, dB)
    W2p = validated_witness(-W2, dA, dB)
    out.update(D_DPS2=D, D_wit_lb=dist_from_witness(W2p, rho), wit2_product_min=product_min(W2p, dA, dB))
    s = sv(rho, dA, dB); n = min(dA * dA, dB * dB)
    p = {k: float((s ** k).sum()) for k in (2, 4, 6)}
    out.update(S1=float(s.sum()), CCNR_noise_thr=ccnr_threshold(rho, dA, dB), S2=p[2], S4=p[4], S6=p[6],
               lb24=lb24(p[2], p[4], n)[0], lb246=lb246(p[2], p[4], p[6], n)[0], purity=float(np.trace(rho @ rho).real))
    def thr(f):
        if f(rho) <= 1: return 0.0
        lo, hi = 0.0, 1.0
        for _ in range(30 if n < 16 else 14):
            mm = (lo + hi) / 2
            if f((1 - mm) * rho + mm * np.eye(d) / d) > 1: lo = mm
            else: hi = mm
        return lo
    def f24(r):
        q = sv(r, dA, dB); return lb24((q ** 2).sum(), (q ** 4).sum(), n)[0]
    def f246(r):
        q = sv(r, dA, dB); return lb246((q ** 2).sum(), (q ** 4).sum(), (q ** 6).sum(), n)[0]
    out.update(lb24_noise_thr=thr(f24), lb246_noise_thr=thr(f246))
    ev = np.linalg.eigvalsh(rho); evp = np.linalg.eigvalsh(pt_A(rho, dA, dB))
    pos = ev[ev > 1e-7]
    distinct = []
    for x in sorted(pos):
        if not distinct or x - distinct[-1][-1] > 1e-5: distinct.append([x])
        else: distinct[-1].append(x)
    out.update(rank=int(len(pos)), eig=[float(x) for x in ev], n_distinct_eig=len(distinct),
               mult=[len(g) for g in distinct], pt_min=float(evp.min()),
               rank_PT=int(np.sum(evp > 1e-7)), real=bool(np.abs(rho.imag).max() < 1e-8),
               C3=float(np.sum(evp ** 3) - np.sum(ev ** 3)), lie_sym_dim=local_sym_dim(rho, dA, dB))
    if dA == dB:
        S = np.eye(d)[[dB * (i % dA) + i // dA for i in range(d)]]
        out["swap_sym"] = bool(np.abs(S @ rho @ S.T - rho).max() < 1e-6)
    return out


def kandydaci():
    out = [("ref_tiles", tiles()[0], 3, 3), ("ref_pyramid", pyramid()[0], 3, 3),
           ("ref_horo33_a0.2", horodecki33(0.2), 3, 3), ("ref_ikosaedr", ikosaedr(), 3, 3), ("ref_horo24_b0.3", horodecki24(0.3), 2, 4)]
    for dims, (dA, dB) in (("33", (3, 3)), ("24", (2, 4))):
        for miara in ("rob", "dist", "ccnr", "mom24", "mom246"):
            fs = [f for f in glob.glob(os.path.join(TU, f"ckpt_{miara}_{dims}*.json"))] if miara[:3] != "mom" else \
                 ([os.path.join(TU, f"ckpt_{miara}.json")] if dims == "33" else [])
            best = None
            for f in fs:
                if not os.path.exists(f): continue
                for k, v in json.load(open(f)).items():
                    if best is None or v["best"] > best[0]:
                        best = (v["best"], f[:-5] + ".npz", k)
            if best:
                out.append((f"best_{miara}_{dims}", np.load(best[1])[best[2]], dA, dB))
    for dims, (dA, dB) in (("33", (3, 3)), ("24", (2, 4)), ("44", (4, 4))):
        p = os.path.join(TU, f"ckpt_ccnrdelta_{dims}.json")
        if not os.path.exists(p): continue
        ck = json.load(open(p)); z = np.load(p[:-5] + ".npz")
        for delta in sorted({v["delta"] for v in ck.values()}):
            k = max((k for k in ck if ck[k]["delta"] == delta), key=lambda k: ck[k]["best"])
            if delta == 0.0 or dims == "44":
                out.append((f"ccnrdelta_{dims}_d{delta}", z[k], dA, dB))
    return out


def tabela_e():
    """(e): CCNR margin (delta), lambda_min(rho^G), lambda_min(rho), CCNR noise threshold for best states."""
    out = {}
    for dims, (dA, dB) in (("33", (3, 3)), ("24", (2, 4)), ("44", (4, 4))):
        p = os.path.join(TU, f"ckpt_ccnrdelta_{dims}.json")
        if not os.path.exists(p): continue
        ck = json.load(open(p)); z = np.load(p[:-5] + ".npz"); rows = []
        for delta in sorted({v["delta"] for v in ck.values()}):
            k = max((k for k in ck if ck[k]["delta"] == delta), key=lambda k: ck[k]["best"])
            r = z[k]
            rows.append(dict(delta=delta, seed=k.split("|")[1], n_seeds=sum(1 for v in ck.values() if v["delta"] == delta),
                             margin=float(sv(r, dA, dB).sum() - 1), lmin_PT=float(np.linalg.eigvalsh(pt_A(r, dA, dB)).min()),
                             lmin=float(np.linalg.eigvalsh(r).min()), p_CCNR=ccnr_threshold(r, dA, dB),
                             rank=int(np.sum(np.linalg.eigvalsh(r) > 1e-7)), purity=float(np.trace(r @ r).real)))
        out[dims] = rows
    return out


if __name__ == "__main__":
    cache_p = os.path.join(TU, "cache_analysis.json")
    cache = json.load(open(cache_p)) if os.path.exists(cache_p) else {}
    stany = {}
    for nm, rho, dA, dB in kandydaci():
        rho = clean_state(rho, dA, dB); check_state(rho, dA, dB, nm)
        key = nm + ":" + str(abs(hash(np.round(rho, 10).tobytes())))
        stany[nm] = rho
        if key not in cache:
            cache[key] = dict(nazwa=nm, dims=[dA, dB], **miary(rho, dA, dB))
            atomic_json(cache_p, cache)
        m = cache[key]
        print(f"{nm:20s} pDPS2 {m['p_DPS2_B']:.4f}/{m['p_DPS2_A']:.4f} k3 {m['p_DPS3']:.4f} prodmin {m['wit_product_min']:+.1e} "
              f"D {m['D_DPS2']:.4f} S1 {m['S1']:.4f} thrCCNR {m['CCNR_noise_thr']:.4f} lb24 {m['lb24']:.4f} lb246 {m['lb246']:.4f} "
              f"thr24/246 {m['lb24_noise_thr']:.4f}/{m['lb246_noise_thr']:.4f} P {m['purity']:.3f} S6 {m['S6']:.2e} rank {m['rank']} mult {m['mult']} real {m['real']} lie {m['lie_sym_dim']}", flush=True)
    atomic_npz(os.path.join(TU, "best_states.npz"), **stany)
    E = tabela_e()
    for dims, rows in E.items():
        for r in rows:
            print(f"(e) {dims} delta {r['delta']:.3f}: margin {r['margin']:.4f} lminPT {r['lmin_PT']:.4f} lmin {r['lmin']:.4f} "
                  f"pCCNR {r['p_CCNR']:.4f} rank {r['rank']} ({r['seed']}, {r['n_seeds']} ziaren)")
    W = {v["nazwa"]: v for k, v in cache.items() if v["nazwa"] in stany and
         k == v["nazwa"] + ":" + str(abs(hash(np.round(clean_state(stany[v["nazwa"]], *v["dims"]), 10).tobytes())))}
    W["e_wnetrze_PPT"] = E
    HS = {}
    for f in sorted(glob.glob(os.path.join(TU, "ckpt_hs_*.json"))):
        ck = json.load(open(f)); k = max(ck, key=lambda k: ck[k]["best"])
        HS[os.path.basename(f)[8:-5]] = dict(seed=k, n_ziaren=len(ck), **ck[k])
        stany["hs_" + os.path.basename(f)[8:-5]] = np.load(f[:-5] + ".npz")[k]
    W["hs_promien"] = HS
    atomic_npz(os.path.join(TU, "best_states.npz"), **stany)
    atomic_json(os.path.join(TU, "results.json"), W)
