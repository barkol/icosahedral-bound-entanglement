"""NULL CONTROL (null_control): copy of two_copy_experiment/analysis.py; estimator, calibration and
bootstrap unchanged, decision rule replaced by the null rule (decide(): N1, N2, Delta to the rho_ico job).
Planned analysis of the multi-copy protocol job (estimator, calibration, bootstrap, decision rule from
parameters.PARAMS). Source of this file is part of the plan hash.

  analysis.py --wyniki results/<job_id>.npz          real data (K9[c, t, 32], K4[c, u, 16] from plan.py --odbierz)
  analysis.py --sym <scen> [--rep r]                synthetic counts sim/counts_<scen>_<r>.npz (simulation.py)
  analysis.py --oczekiwane <scen>                   plug-in on the EXPECTED distributions (asymptotic value, no noise)
  analysis.py --mc <scen> --n N [--B 300]           N synthetic realisations: mean, empirical sd vs bootstrap sd,
                                                   coverage; checkpoint after every realisation (resumable)
Outputs: results/analysis_<tag>.json, logs/analysis_<tag>.log.

Estimator (per probe P):
  read-out: per tile and measured qubit, e01 = P(1 | prepared 0), e10 = P(0 | prepared 1) from the in-job calibration
  circuits; per-shot weights w(x) = prod_q (A_q^{-T} g_q)(x_q) (unbiased inverse of the product assignment matrix);
  k = 2: g_anc = (1, -1), g_reg = (1, 0) -> X = Z_anc 1[copy 1 = 0000]; k = 1: g = (1, 0) -> 1[copy = 0000].
  y_s = mean over all slots of type s; ensemble: y_ens2 = mean of the 16 member pairs, y_ens1 = mean of the 4 members.
  calibration: OLS y = f_k v + b_k over the reference types (v ideal, from data/probes.json); m_k = (y_ens_k - b_k)/f_k.
  F_hat = 1 - m1^2/m2."""
import argparse, json, sys, time
import numpy as np
from common import HERE, DANE, WYNIKI, LOGI, SYM, atomic_json
from parameters import PARAMS
import design as PR


# ------------------------------------------------------------------------------------------------ setup
def load_setup():
    plan = json.load(open(HERE / "plan" / "plan.json"))
    S = json.load(open(DANE / "probes.json"))
    d = plan["design"]
    C = d["n_circuits"]
    n9, n4 = plan["n9"], plan["n4"]
    types2, types1 = PR.slot_types()
    idx2 = {k: i for i, k in enumerate(types2)}; idx1 = {k: i for i, k in enumerate(types1)}
    T9 = -np.ones((C, n9), int); T4 = -np.ones((C, n4), int)
    kal = []
    for c, ci in enumerate(d["circuits"]):
        if ci["kind"] == "kal":
            kal.append((c, ci["t9"], ci["t4"]))
            continue
        T9[c] = [idx2[k] for k in ci["t9"]]; T4[c] = [idx1[k] for k in ci["t4"]]
    ideal = {}
    for P in PARAMS["sondy"]:
        pr = S["probes"][P]
        ideal[P] = dict(F=pr["F"], m1=pr["m1"], m2=pr["m2"], ref1=pr["ref1"], ref2=pr["ref2"], p=pr["p_members"],
                        m2_pairs=pr["m2_pairs"])
    return dict(plan=plan, S=S, C=C, n9=n9, n4=n4, types2=types2, types1=types1, T9=T9, T4=T4, kal=kal, ideal=ideal)


def bits(n):
    return ((np.arange(2 ** n)[:, None] >> np.arange(n)[None, :]) & 1)      # [x, k]


B5, B4 = bits(5), bits(4)


def readout_rates(K, kal, nb, B):
    """K[c, t, x] -> e01[t, k], e10[t, k] from calibration circuits (pattern string per tile)."""
    n_t = K.shape[1]
    n0 = np.zeros((n_t, nb)); n01 = np.zeros((n_t, nb)); n1 = np.zeros((n_t, nb)); n10 = np.zeros((n_t, nb))
    for c, pats in kal:
        for t in range(n_t):
            cnt = K[c, t]
            tot = cnt.sum()
            obs1 = cnt @ B                                   # number of shots with bit k = 1
            for k in range(nb):
                if pats[t][k] == "0":
                    n0[t, k] += tot; n01[t, k] += obs1[k]
                else:
                    n1[t, k] += tot; n10[t, k] += tot - obs1[k]
    return n01 / n0, n10 / n1


def weights(e01, e10, g_list, B):
    """W[t, x] = prod_k (A_k^{-T} g_k)(x_k), A = [[1-e01, e10], [e01, 1-e10]] (obs, true)."""
    n_t, nb = e01.shape
    W = np.ones((n_t, B.shape[0]))
    for k in range(nb):
        g = np.asarray(g_list[k], float)
        det = (1 - e01[:, k]) * (1 - e10[:, k]) - e01[:, k] * e10[:, k]
        # A^{-1} = [[1-e10, -e10], [-e01, 1-e01]] / det ; w = A^{-T} g
        w0 = ((1 - e10[:, k]) * g[0] - e01[:, k] * g[1]) / det
        w1 = (-e10[:, k] * g[0] + (1 - e01[:, k]) * g[1]) / det
        W *= np.where(B[None, :, k] == 1, w1[:, None], w0[:, None])
    return W


def slot_means(K, T, W, n_types):
    """Mean of the per-shot estimator per slot type (equal shots per slot): y[s]."""
    tot = K.sum(-1)
    val = np.einsum("ctx,tx->ct", K, W) / np.where(tot > 0, tot, 1)
    y = np.zeros(n_types); n = np.zeros(n_types)
    m = T >= 0
    np.add.at(y, T[m], val[m]); np.add.at(n, T[m], 1)
    return y / n


def estimate(K9, K4, su, detail=False):
    e01_9, e10_9 = readout_rates(K9, [(c, p9) for c, p9, _ in su["kal"]], 5, B5)
    e01_4, e10_4 = readout_rates(K4, [(c, p4) for c, _, p4 in su["kal"]], 4, B4)
    W2 = weights(e01_9, e10_9, [(1, -1)] + [(1, 0)] * 4, B5)        # Z_anc 1[copy 1 = 0000]
    W2r = weights(e01_9, e10_9, [(1, 1)] + [(1, 0)] * 4, B5)       # 1[copy 1 = 0000], ancilla ignored
    W1 = weights(e01_4, e10_4, [(1, 0)] * 4, B4)
    sgn = np.array([-1.0 if PR.parse(k)["flip"] else 1.0 for k in su["types2"]])
    y2 = slot_means(K9, su["T9"], W2, len(su["types2"])) * sgn
    r2 = slot_means(K9, su["T9"], W2r, len(su["types2"]))
    y1 = slot_means(K4, su["T4"], W1, len(su["types1"]))
    i2 = {k: i for i, k in enumerate(su["types2"])}; i1 = {k: i for i, k in enumerate(su["types1"])}
    out = {}
    for P in PARAMS["sondy"]:
        idl = su["ideal"][P]
        k2 = [k for k in su["types2"] if PR.parse(k)["probe"] == P]
        mem2 = [k for k in k2 if PR.role(k) == "cel"]
        ref2 = [k for k in k2 if PR.role(k) == "ref"]
        mem1 = [f"k1|{P}|m{i}" for i in range(4)]
        r1 = [f"k1|{P}|{r}" for r in PARAMS["ref1"]]
        v2 = np.array([idl["ref2"][",".join(PR.parse(k)["states"])] for k in ref2])
        Y2 = np.array([y2[i2[k]] for k in ref2]); R2 = np.array([r2[i2[k]] for k in ref2])
        v1 = np.array([idl["ref1"][r] for r in PARAMS["ref1"]]); Y1 = np.array([y1[i1[k]] for k in r1])
        (f2, g2), *_ = np.linalg.lstsq(np.column_stack([v2, R2]), Y2, rcond=None)
        f1, b1 = np.polyfit(v1, Y1, 1)
        ens2 = np.mean([y2[i2[k]] for k in mem2]); rens = np.mean([r2[i2[k]] for k in mem2])
        ens1 = np.mean([y1[i1[k]] for k in mem1])
        m2 = (ens2 - g2 * rens) / f2; m1 = (ens1 - b1) / f1
        F = 1 - m1 ** 2 / m2
        o = dict(F=F, m1=m1, m2=m2, f1=f1, b1=b1, f2=f2, g2=g2, r_ens=rens)
        if detail:
            cal = lambda k: (y2[i2[k]] - g2 * r2[i2[k]]) / f2
            diag = np.mean([cal(k) for k in mem2 if PR.parse(k)["states"][0] == PR.parse(k)["states"][1]])
            off = np.mean([cal(k) for k in mem2 if PR.parse(k)["states"][0] != PR.parse(k)["states"][1]])
            pop = {k: (idl["ref1"][PR.parse(k)["states"][0]] + idl["ref1"][PR.parse(k)["states"][1]]) / 2 for k in ref2}
            fr, br = np.polyfit(np.array([pop[k] for k in ref2]), R2, 1)
            m1_2k = (rens - br) / fr
            (f3, g3, b3), *_ = np.linalg.lstsq(np.column_stack([v2, R2, np.ones_like(v2)]), Y2, rcond=None)
            F3 = 1 - m1 ** 2 / ((ens2 - g3 * rens - b3) / f3)
            per_var = {}
            for w in PARAMS["warianty"]:
                rw = [k for k in ref2 if k.endswith("|" + w)]; mw = [k for k in mem2 if k.endswith("|" + w)]
                (fw, gw), *_ = np.linalg.lstsq(np.column_stack([[idl["ref2"][",".join(PR.parse(k)["states"])] for k in rw],
                                                                [r2[i2[k]] for k in rw]]), [y2[i2[k]] for k in rw], rcond=None)
                m2w = (np.mean([y2[i2[k]] for k in mw]) - gw * np.mean([r2[i2[k]] for k in mw])) / fw
                per_var[w] = dict(f2=fw, g2=gw, m2=m2w, F=1 - m1 ** 2 / m2w)
            # leave-one-reference-pair-out closure (both variants of the pair left out together)
            loo = {}
            for pair in sorted({",".join(PR.parse(k)["states"]) for k in ref2}):
                keep = np.array([",".join(PR.parse(k)["states"]) != pair for k in ref2])
                (ff, gg), *_ = np.linalg.lstsq(np.column_stack([v2[keep], R2[keep]]), Y2[keep], rcond=None)
                pred = np.mean([(Y2[j] - gg * R2[j]) / ff for j in np.where(~keep)[0]])
                loo[pair] = float(pred - idl["ref2"][pair])
            loo1 = []
            for j in range(len(v1)):
                msk = np.arange(len(v1)) != j
                ff, bb = np.polyfit(v1[msk], Y1[msk], 1)
                loo1.append(float((Y1[j] - bb) / ff - v1[j]))
            o.update(diag_mean=diag, diag_ideal=float(np.mean(idl["p"])), offdiag_mean=off, m1_z_2kopii=m1_2k,
                     model3=dict(f2=f3, g2=g3, b2=b3, F=F3), warianty=per_var, loo_ref2=loo, loo_ref1=loo1,
                     y_ref2={k: [float(y2[i2[k]]), float(r2[i2[k]])] for k in ref2}, y_ens2=ens2, y_ens1=ens1)
        out[P] = o
    if detail:
        out["odczyt"] = dict(e01_9=e01_9.tolist(), e10_9=e10_9.tolist(), e01_4=e01_4.tolist(), e10_4=e10_4.tolist())
    return out


# ------------------------------------------------------------------------------------------------ bootstrap
def subset_tiles(su, t9, t4):
    """Setup restricted / resampled to tiles t9, t4 (calibration patterns follow their tiles)."""
    kal = [(c, [p9[i] for i in t9], [p4[i] for i in t4]) for c, p9, p4 in su["kal"]]
    return dict(su, T9=su["T9"][:, t9], T4=su["T4"][:, t4], kal=kal, n9=len(t9), n4=len(t4))


def boot(K9, K4, su, B, seed, two_stage=False, ckpt=None):
    rng = np.random.default_rng(seed)
    n9, n4 = su["n9"], su["n4"]
    vals = {P: [] for P in PARAMS["sondy"]}
    for b in range(B):
        if two_stage:
            t9 = rng.integers(0, n9, n9); t4 = rng.integers(0, n4, n4)
            k9, k4 = K9[:, t9], K4[:, t4]
            su_b = subset_tiles(su, t9, t4)
        else:
            k9, k4, su_b = K9, K4, su
        n = k9.sum(-1)
        r9 = rng.multinomial(n, k9 / n[..., None])
        n_ = k4.sum(-1)
        r4 = rng.multinomial(n_, k4 / n_[..., None])
        e = estimate(r9, r4, su_b)
        for P in PARAMS["sondy"]:
            vals[P].append(e[P]["F"])
    return {P: np.array(v) for P, v in vals.items()}


def decide(est, sd, sd2):
    """Null rule (parameters.PARAMS['regula']): N1 |F0| <= 2 sd, N2 F0 + 1.645 sd <= 1/12; Delta = F_ico - F0."""
    R = {}
    P0 = PARAMS["sondy"][0]
    F0, s0 = est[P0]["F"], sd[P0]
    ico = PARAMS["ico"]
    R["z0"] = F0 / s0
    R["N1"] = bool(abs(F0) <= 2 * s0)
    R["U95"] = F0 + 1.645 * s0
    R["N2"] = bool(R["U95"] <= 1 / 12)
    R["PASS"] = bool(R["N1"] and R["N2"])
    if R["PASS"]:
        R["werdykt"] = "PASS: no calibration artifact at zero-control level"
    elif not R["N1"] and F0 > 0:
        R["werdykt"] = "FAIL (N1, F0 > 0): positive artifact; report Delta instead of F_ico"
    elif not R["N1"]:
        R["werdykt"] = "FAIL (N1, F0 < 0): negative bias; F_ico likely underestimated; report Delta"
    else:
        R["werdykt"] = "UNRELIABLE (N1 yes, N2 no): precision too low"
    d = ico["F"] - F0
    sdd = float(np.sqrt(ico["sd_boot"] ** 2 + s0 ** 2))
    R["Delta"] = dict(F_ico=ico["F"], F0=F0, Delta=d, sd=sdd, z=d / sdd, job_ico=ico["job"])
    if sd2 is not None:
        sdd2 = float(np.sqrt(ico["sd_dwustopniowe"] ** 2 + sd2[P0] ** 2))
        R["Delta"].update(sd_dwustopniowe=sdd2, z_dwustopniowe=d / sdd2)
    R["z0_delta"] = {f"{x:.0%}": F0 / np.sqrt(s0 ** 2 + ((1 - F0) * x) ** 2) for x in PARAMS["delta_pasmo"]}
    R["sd_dwustopniowe"] = sd2
    R["NIE_twierdzimy"] = PARAMS["regula"]["NIE"]
    return R


def run_one(K9, K4, su, tag, log, B=None, two_stage=True):
    B = B or PARAMS["bootstrap"]["B"]
    t0 = time.time()
    est = estimate(K9, K4, su, detail=True)
    bs = boot(K9, K4, su, B, PARAMS["bootstrap"]["seed"])
    sd = {P: float(np.std(v, ddof=1)) for P, v in bs.items()}
    sd2 = None
    if two_stage:
        bs2 = boot(K9, K4, su, max(200, B // 4), PARAMS["bootstrap"]["seed"] + 1, two_stage=True)
        sd2 = {P: float(np.std(v, ddof=1)) for P, v in bs2.items()}
    # jackknife over 9-tiles (leave one tile out)
    jk = {P: [] for P in PARAMS["sondy"]}
    for t in range(su["n9"]):
        keep = [i for i in range(su["n9"]) if i != t]
        e = estimate(K9[:, keep], K4, subset_tiles(su, keep, list(range(su["n4"]))))
        for P in PARAMS["sondy"]:
            jk[P].append(e[P]["F"])
    n = su["n9"]
    sd_jk = {P: float(np.sqrt((n - 1) / n * np.sum((np.array(v) - np.mean(v)) ** 2))) for P, v in jk.items()}
    R = decide(est, sd, sd2)
    res = dict(tag=tag, estymaty=est, sd_boot=sd, sd_dwustopniowe=sd2, sd_jackknife_kafelki9=sd_jk,
               bootstrap_kwantyle={P: np.quantile(v, [0.025, 0.5, 0.975]).tolist() for P, v in bs.items()},
               decyzja=R, B=B, czas_s=time.time() - t0)
    for P in PARAMS["sondy"]:
        e = est[P]
        log(f"[{tag}] {P}: F_hat = {e['F']:.4f} +- {sd[P]:.4f} (boot shot), +- {sd2[P] if sd2 else float('nan'):.4f} "
            f"(2-st.), +- {sd_jk[P]:.4f} (jackknife tiles) | ideal {su['ideal'][P]['F']:.4f} | m1 {e['m1']:.4f} "
            f"(ideal {su['ideal'][P]['m1']:.4f}, z 2 copies {e['m1_z_2kopii']:.4f}) m2 {e['m2']:.5f} (ideal "
            f"{su['ideal'][P]['m2']:.5f}; diag {e['diag_mean']:.4f}/{e['diag_ideal']:.4f}, offdiag {e['offdiag_mean']:+.5f}) | "
            f"f1 {e['f1']:.3f} b1 {e['b1']:+.4f} f2 {e['f2']:.3f} g2 {e['g2']:+.4f} | model with free term: F "
            f"{e['model3']['F']:.4f} b {e['model3']['b2']:+.4f} | variants n/f: F {e['warianty']['n']['F']:.4f} / "
            f"{e['warianty']['f']['F']:.4f}, g2 {e['warianty']['n']['g2']:+.4f} / {e['warianty']['f']['g2']:+.4f} | LOO ref2 "
            f"{ {k: round(v, 4) for k, v in e['loo_ref2'].items()} } ref1 {np.round(e['loo_ref1'], 4).tolist()}")
    D = R["Delta"]
    log(f"[{tag}] NULL RULE: F0 = {est[PARAMS['sondy'][0]]['F']:+.4f}, z0 = {R['z0']:+.2f}, N1 (|F0| <= 2 sd) "
        f"{'YES' if R['N1'] else 'NO'}, U95 = {R['U95']:.4f}, N2 (U95 <= 1/12) {'YES' if R['N2'] else 'NO'} -> "
        f"{R['werdykt']} | Delta = F_ico - F0 = {D['Delta']:.4f} +- {D['sd']:.4f} (z {D['z']:.2f}); 2-st.: +- "
        f"{D.get('sd_dwustopniowe', float('nan')):.4f} (z {D.get('z_dwustopniowe', float('nan')):.2f}) [{res['czas_s']:.0f} s]")
    return res


def load_counts(path, su):
    z = np.load(path)
    if str(z["plan_hash"]) != su["plan"]["plan_hash"]:
        raise SystemExit(f"ERROR: {path} for different plan ({str(z['plan_hash'])[:12]} != {su['plan']['plan_hash'][:12]})")
    K9, K4 = z["K9"], z["K4"]
    if K9.shape != (su["C"], su["n9"], 32) or K4.shape != (su["C"], su["n4"], 16):
        raise SystemExit(f"ERROR: count shape {K9.shape} {K4.shape}")
    if np.any(K9.sum(-1) != su["plan"]["shots"]) or np.any(K4.sum(-1) != su["plan"]["shots"]):
        raise SystemExit("ERROR: number of shots in slot != plan")
    return K9, K4


def main():
    from common import log_to
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--wyniki"); g.add_argument("--sym"); g.add_argument("--oczekiwane"); g.add_argument("--mc")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--B", type=int, default=None)
    a = ap.parse_args()
    su = load_setup()
    if a.wyniki:
        tag = "data_" + a.wyniki.split("/")[-1].replace(".npz", "")
        log = log_to(LOGI / f"analysis_{tag}.log")
        K9, K4 = load_counts(a.wyniki, su)
        res = run_one(K9, K4, su, tag, log, B=a.B)
        atomic_json(WYNIKI / f"analysis_{tag}.json", res)
    elif a.sym:
        tag = f"sym_{a.sym}_{a.rep}"
        log = log_to(LOGI / f"analysis_{tag}.log")
        K9, K4 = load_counts(SYM / f"counts_{a.sym}_{a.rep}.npz", su)
        res = run_one(K9, K4, su, tag, log, B=a.B)
        atomic_json(SYM / f"analysis_{tag}.json", res)
    elif a.oczekiwane:
        import simulation as SY
        log = log_to(LOGI / f"analysis_expected_{a.oczekiwane}.log")
        plan, E9, E4 = SY.expected_tables(a.oczekiwane)
        n = plan["shots"]
        est = estimate(E9 * n, E4 * n, su, detail=True)       # plug-in on expected counts (non-integer is fine)
        for P in PARAMS["sondy"]:
            e = est[P]
            log(f"[expected {a.oczekiwane}] {P}: F_asympt = {e['F']:.5f} (ideal {su['ideal'][P]['F']:.5f}, load "
                f"{e['F'] - su['ideal'][P]['F']:+.5f}); m1 {e['m1']:.5f}/{su['ideal'][P]['m1']:.5f}, m2 {e['m2']:.5f}/"
                f"{su['ideal'][P]['m2']:.5f}; f1 {e['f1']:.4f} b1 {e['b1']:+.5f} f2 {e['f2']:.4f} g2 {e['g2']:+.5f}; "
                f"model3 F {e['model3']['F']:.4f}; warianty F n/f {e['warianty']['n']['F']:.4f}/{e['warianty']['f']['F']:.4f}; "
                f"LOO ref2 { {k: round(v, 4) for k, v in e['loo_ref2'].items()} }; pozadiag {e['offdiag_mean']:+.5f}")
        atomic_json(SYM / f"expected_{a.oczekiwane}.json", est)
    else:
        import simulation as SY
        log = log_to(LOGI / f"analysis_mc_{a.mc}.log")
        ck = SYM / f"mc_{a.mc}.json"
        st = json.load(open(ck)) if ck.exists() else dict(plan_hash=su["plan"]["plan_hash"], reps=[])
        if st["plan_hash"] != su["plan"]["plan_hash"]:
            st = dict(plan_hash=su["plan"]["plan_hash"], reps=[])
        plan, E9, E4 = SY.expected_tables(a.mc)
        n = plan["shots"]
        B = a.B or 300
        while len(st["reps"]) < a.n:
            r = len(st["reps"])
            rng = np.random.default_rng(50000 + r + sum(map(ord, a.mc)))
            K9 = np.array([[rng.multinomial(n, p / p.sum()) for p in row] for row in E9])
            K4 = np.array([[rng.multinomial(n, p / p.sum()) for p in row] for row in E4])
            est = estimate(K9, K4, su)
            bs = boot(K9, K4, su, B, 900 + r)
            st["reps"].append({P: dict(F=est[P]["F"], sd=float(np.std(bs[P], ddof=1))) for P in PARAMS["sondy"]})
            atomic_json(ck, st)
            log(f"[mc {a.mc}] {r + 1}/{a.n}: " + ", ".join(f"{P} {st['reps'][-1][P]['F']:.4f} +- {st['reps'][-1][P]['sd']:.4f}"
                                                         for P in PARAMS["sondy"]))
        summ = {}
        Fas = estimate(E9 * n, E4 * n, su)
        for P in PARAMS["sondy"]:
            F = np.array([x[P]["F"] for x in st["reps"]]); s = np.array([x[P]["sd"] for x in st["reps"]])
            Fid = su["ideal"][P]["F"]
            summ[P] = dict(F_srednia=float(F.mean()), F_asympt=float(Fas[P]["F"]), sd_emp=float(F.std(ddof=1)),
                           sd_boot_srednie=float(s.mean()),
                           pokrycie_2sd_asympt=float(np.mean(np.abs(F - Fas[P]["F"]) <= 2 * s)),
                           pokrycie_2sd_ideal=float(np.mean(np.abs(F - Fid) <= 2 * s)),
                           z_srednie=float(np.mean(F / s)) if P == PARAMS["sondy"][0] else None, n=len(F),
                           P_N1=float(np.mean(np.abs(F) <= 2 * s)), P_N2=float(np.mean(F + 1.645 * s <= 1 / 12)),
                           P_PASS=float(np.mean((np.abs(F) <= 2 * s) & (F + 1.645 * s <= 1 / 12))),
                           kwantyle_F=np.quantile(F, [0.05, 0.5, 0.95]).tolist())
            log(f"[mc {a.mc}] {P}: average {F.mean():.4f} (asympt. {Fas[P]['F']:.4f}, ideal {Fid:.4f}), asymptotic coverage ±2sd "
                f"{summ[P]['pokrycie_2sd_asympt']:.2f}, with average {summ[P]['z_srednie']:.2f}, empirical sd {F.std(ddof=1):.4f}, bootstrap sd "
                f"{s.mean():.4f}, ideal coverage ±2sd {summ[P]['pokrycie_2sd_ideal']:.2f}; P(N1) {summ[P]['P_N1']:.2f}, "
                f"P(N2) {summ[P]['P_N2']:.2f}, P(PASS) {summ[P]['P_PASS']:.2f}")
        st["podsumowanie"] = summ
        atomic_json(ck, st)


if __name__ == "__main__":
    main()
