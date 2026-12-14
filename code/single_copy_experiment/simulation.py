"""Monte Carlo simulation of the whole multiplexed pipeline (design.py + analysis.py) with a noise model per tile.
Scenarios (as in the feasibility study, but every tile has its own errors from the Aachen target):
  aer       -- Aer model (states_tiles.py), asymmetric readout e0 = 0.6 e, e1 = 1.4 e (e = 'measure' error of the qubit);
  pesym     -- 2x noise: a second dose of depolarisation of every member (x = (1 - F) 16/15);
  koher     -- pesym + a fixed coherent rotation exp(-i 0.10 H), H random 2-local, THE SAME on all tiles (worst case);
  koher_kaf -- pesym + an independent H on every tile (tile-dependent coherent errors).
Crosstalk between tiles neglected. Time: conservative model 293 us * shots + 45 ms * circuits.
Results (compute-if-missing, checkpoint per configuration): data/sim/mc_N<N>_<scen>_<sek>.json; summary
data/simulation.json; choice of p (analysis plan) -> data/choice_p.json.
Usage: simulation.py [--reps 200] [--N 10 15 20 23] [--wybierz]"""
import argparse, itertools, json, time
import numpy as np
from common import DANE, LOGI, atomic_json, log_to, czas_kons, czas_fit, US_KONS, OVH_FIT
import design as P
import circuits as O
import analysis as A
from states_tiles import load_all

SYM = DANE / "sim"
SYM.mkdir(exist_ok=True)
SCEN = ("aer", "pesym", "koher", "koher_kaf")
P_GRID = (0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18)
SEKUNDY = (25, 50, 100)


def coherent_U(seed):
    hr = np.random.default_rng(seed)
    H = sum(hr.standard_normal() * P.op4(Ps) for Ps in itertools.product("IXYZ", repeat=4)
            if 0 < sum(c != "I" for c in Ps) <= 2)
    H /= np.linalg.norm(H, 2)
    w, V = np.linalg.eigh(H)
    return V @ np.diag(np.exp(-1j * 0.10 * w)) @ V.conj().T


def tile_states(tiles, scen):
    D = load_all(tiles)
    V = np.load(DANE / "ensemble4.npz")["V"]
    out, ro = [], []
    U_same = coherent_U(7)
    for ti, tile in enumerate(tiles):
        d = D[tuple(tile)]
        rh = d["rhos"].copy()
        if scen in ("pesym", "koher", "koher_kaf"):
            for j in range(4):
                v = O.ideal_vector(j, V)
                F = np.real(v.conj() @ rh[j] @ v); x = (1 - F) * 16 / 15
                rh[j] = (1 - x) * rh[j] + x * np.eye(16) / 16
        if scen == "koher":
            for j in range(4):
                rh[j] = U_same @ rh[j] @ U_same.conj().T
        if scen == "koher_kaf":
            U = coherent_U(1000 + ti)
            for j in range(4):
                rh[j] = U @ rh[j] @ U.conj().T
        out.append(rh); ro.append(d["ro"])
    return np.array(out), np.array(ro)


def readout_A(eps):
    A_ = np.array([[1.]])
    for q in reversed(range(4)):
        e0, e1 = 0.6 * eps[q], 1.4 * eps[q]
        A_ = np.kron(A_, np.array([[1 - e0, e1], [e0, 1 - e1]]))
    return A_


def prob_table(rh, ro):
    """-> Pt[t, j, s, x] (with tile readout), Pk[t, pattern, x]."""
    nt = rh.shape[0]
    Pt = np.zeros((nt, 13, 81, 16)); Pk = np.zeros((nt, 4, 16))
    for t in range(nt):
        A_ = readout_A(ro[t])
        pr = np.real(np.einsum("sxi,jik,sxk->jsx", A.ROT, rh[t], A.ROT.conj()))
        pr = np.clip(pr, 0, None); pr /= pr.sum(-1, keepdims=True)
        Pt[t] = pr @ A_.T
        for k, pat in enumerate(P.KAL):
            Pk[t, k] = A_ @ O.intended_kal(pat)
    return Pt, Pk


def design_for(N, shots=1):
    K = json.load(open(DANE / "tiles.json"))
    tiles = K["wybory"][str(N)]["kafelki"]
    return P.build_design(tiles, shots)


def shots_at(design, seconds):
    C = design["n_circuits"]
    return int((seconds - OVH_FIT * C) / (US_KONS * C))


def prob_circuits(design, Pt, Pk):
    C, N = design["n_circuits"], design["N"]
    Pc = np.zeros((C, N, 16))
    for c, ci in enumerate(design["circuits"]):
        for t, sl in enumerate(ci["tiles"]):
            if sl[0] == "tomo":
                Pc[c, t] = Pt[t, sl[1], sl[2]]
            else:
                Pc[c, t] = Pk[t, P.KAL.index(sl[1])]
    return Pc


def truth(design, rh, ps):
    pj = A.Proj(design)
    out = {}
    for p in ps:
        w = P.weights(p)
        r = np.zeros((16, 16), complex)
        for j in range(13):
            idx = pj.per_state[j]
            r += w[j] * np.mean([rh[pj.slot_tile[i], j] for i in idx], axis=0)
        out[p] = A.stats_rho(r, pj)
    return out


def synthetic_counts(design, scen, seconds=None, seed=1):
    """One realization of counts for the project (for testing analysis.py --sym)."""
    rh, ro = tile_states(design["tiles"], scen)
    Pt, Pk = prob_table(rh, ro)
    Pc = prob_circuits(design, Pt, Pk)
    n = design["shots"] if not seconds else shots_at(design, seconds)
    rng = np.random.default_rng(seed)
    K = rng.multinomial(n, Pc.reshape(-1, 16)).reshape(Pc.shape)
    import json as _j
    pr = _j.load(open(DANE / "plan_record.json"))["p"] if (DANE / "plan_record.json").exists() else 0.12
    return K, truth(design, rh, [pr])[pr]


def mc(N, scen, seconds, reps, log):
    f = SYM / f"mc_N{N}_{scen}_{seconds}.json"
    if f.exists():
        return json.load(open(f))
    t0 = time.time()
    design = design_for(N)
    if seconds == "plan":
        n = json.load(open(DANE.parent / "plan" / "plan.json"))["shots"]
    else:
        n = shots_at(design, seconds)
    design["shots"] = n
    rh, ro = tile_states(design["tiles"], scen)
    Pt, Pk = prob_table(rh, ro)
    Pc = prob_circuits(design, Pt, Pk).reshape(-1, 16)
    pj = A.Proj(design)
    rng = np.random.default_rng(1000 * N + 10 * SCEN.index(scen) + (seconds if seconds != "plan" else 999))
    vals = {p: dict(W=[], lam=[]) for p in P_GRID}
    for _ in range(reps):
        K = rng.multinomial(n, Pc).reshape(design["n_circuits"], N, 16)
        r = A.estimate(K, pj, P_GRID)
        for p in P_GRID:
            vals[p]["W"].append(r[p]["W"]); vals[p]["lam"].append(r[p]["lam"])
    tr = truth(design, rh, P_GRID)
    out = dict(N=N, scen=scen, seconds=seconds, shots=n, n_circuits=design["n_circuits"],
               czas_kons=czas_kons(n * design["n_circuits"], design["n_circuits"]),
               czas_fit=czas_fit(n * design["n_circuits"], design["n_circuits"]), reps=reps, p={})
    for p in P_GRID:
        W = np.array(vals[p]["W"]); L = np.array(vals[p]["lam"])
        out["p"][str(p)] = dict(prawda=tr[p], W_mean=W.mean(), W_sd=W.std(ddof=1), lam_mean=L.mean(), lam_sd=L.std(ddof=1),
                                z_CCNR=(W.mean() - 1) / W.std(ddof=1), z_PPT=L.mean() / L.std(ddof=1),
                                frac_W_gt1=float(np.mean(W > 1)), frac_lam_gt0=float(np.mean(L > 0)))
    atomic_json(f, out)
    best = max(out["p"].items(), key=lambda kv: min(kv[1]["z_CCNR"], kv[1]["z_PPT"]))
    log(f"N={N:2d} {scen:9s} {seconds!s:>4} s ({n} shots/circuits): best p={best[0]} z_CCNR {best[1]['z_CCNR']:.1f} "
        f"z_PPT {best[1]['z_PPT']:.1f} | p=0.12: {out['p']['0.12']['z_CCNR']:.1f}/{out['p']['0.12']['z_PPT']:.1f} "
        f"[{time.time() - t0:.0f} s]")
    return out


def heterogeneity(N, log):
    """Margin loss from inhomogeneity: rho_bar (all tiles) vs best tile vs tile average."""
    design = design_for(N)
    pj = A.Proj(design)
    res = {}
    for scen in SCEN:
        rh, ro = tile_states(design["tiles"], scen)
        tr = truth(design, rh, P_GRID)
        per = {}
        for p in P_GRID:
            w = P.weights(p)
            st = [A.stats_rho(sum(w[j] * rh[t, j] for j in range(13)), pj) for t in range(N)]
            Wt = np.array([s["W"] for s in st]); Lt = np.array([s["lam"] for s in st])
            per[str(p)] = dict(rho_bar=dict(W=tr[p]["W"], lam=tr[p]["lam"]),
                               najlepszy_W=float(Wt.max()), najlepszy_lam=float(Lt.max()),
                               srednia_W=float(Wt.mean()), srednia_lam=float(Lt.mean()),
                               min_W=float(Wt.min()), min_lam=float(Lt.min()),
                               strata_W_vs_najlepszy=float(Wt.max() - tr[p]["W"]))
        res[scen] = per
        q = per["0.12"]
        log(f"N={N} {scen:9s} p=0.12: rho_bar W {q['rho_bar']['W']:.4f} lam {q['rho_bar']['lam']:.4f} | tiles W "
            f"{q['min_W']:.4f}..{q['najlepszy_W']:.4f} lam {q['min_lam']:.4f}..{q['najlepszy_lam']:.4f}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--N", type=int, nargs="*", default=None)
    ap.add_argument("--wybierz", action="store_true", help="Choice of N and p (planned rule) -> data/choice_p.json")
    ap.add_argument("--plan", action="store_true", help="MC for plan (N, shots from plan/plan.json), all scenarios")
    a = ap.parse_args()
    log = log_to(LOGI / "simulation.log")
    K = json.load(open(DANE / "tiles.json"))
    Ns = a.N or sorted(int(n) for n in K["wybory"])
    summ = json.load(open(DANE / "simulation.json")) if (DANE / "simulation.json").exists() else dict(mc={}, niejednorodnosc={})
    for N in Ns:
        if str(N) not in summ["niejednorodnosc"]:
            summ["niejednorodnosc"][str(N)] = heterogeneity(N, log)
            atomic_json(DANE / "simulation.json", summ)
        for sec in SEKUNDY:
            for scen in SCEN:
                o = mc(N, scen, sec, a.reps, log)
                summ["mc"][f"N{N}_{scen}_{sec}"] = o
            atomic_json(DANE / "simulation.json", summ)
    if a.plan:
        plan = json.load(open(DANE.parent / "plan" / "plan.json"))
        for scen in SCEN:
            summ["mc"][f"N{plan['N']}_{scen}_plan"] = mc(plan["N"], scen, "plan", a.reps, log)
        atomic_json(DANE / "simulation.json", summ)
        return
    if a.wybierz:
        # rule (set before data): for plan budget (100 s, conservative model) choose (N, p) maximizing
        # minimum over scenarios {aer, pesym, koher} with min(z_CCNR, z_PPT); tie -> larger N.
        best = None
        tab = {}
        for N in Ns:
            for p in P_GRID:
                zs = [min(summ["mc"][f"N{N}_{s}_100"]["p"][str(p)]["z_CCNR"], summ["mc"][f"N{N}_{s}_100"]["p"][str(p)]["z_PPT"])
                      for s in ("aer", "pesym", "koher")]
                tab[f"N{N}_p{p}"] = dict(min_z=min(zs), z=zs)
                key = (round(min(zs), 2), N)
                if best is None or key > best[0]:
                    best = (key, N, p)
        out = dict(regula="max_{N,p} min_{aer,pesym,koher} min(z_CCNR, z_PPT) at 100 s (model 293 us + 45 ms); tie -> larger N",
                   N=best[1], p=best[2], min_z=best[0][0], tabela=tab)
        atomic_json(DANE / "choice_p.json", out)
        log(f"CHOICE: N = {best[1]}, p = {best[2]} (min z = {best[0][0]:.2f})")


if __name__ == "__main__":
    main()
