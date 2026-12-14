"""Zero-cost analysis of the gap F on existing data ibm_aachen (job db0cks6p9f3c73dakfeg). Environment: envs/ml (qiskit).
Exploratory analysis, not part of the analysis plan.

State: rho_bar(p) from experiment project (analysis.py), p = 0 -> mixture of 4 ensemble members with equal weights (without code settings).
Quantities (after local code filter, rho_c = Pi rho Pi / Tr):
  Q1 spectrum rho_c(0), weight outside 4 dominant directions;
  Q2 F(P4^) -- gap of dominant 4-dim subspace (subspace property, NOT entanglement certificate);
     distance ||P4^ - P_zakres||_op;
  Q3 witness of the gap with upper set ideal kernel: w(p) = Tr[P_jadro rho_c] - F_cert, F_cert = 0.1111111103 (DPS k=2);
     Tr[W16 rho16] < 0 certifies entanglement (W16 = Pi (P_jadro - F_cert) Pi is witness on 4x4 without postselection);
  Q4 window p where simultaneously lambda_min(rho_c^Gamma) > 0 and w < 0 (BE range path, post hoc);
  Q5 variant with kernel from data: P4 from half A shots, witness on half B, F_lower(P4) >= F_cert - ||P4 - P_zakres||_op.
Uncertainties: bootstrap over shots (B = 1000) and two-stage (B = 1000), Hoeffding for w (conditionally on readout calibration).
Pre-data checks: (S1) expected counts of ideal settings -> rho_ico exactly, F = 1/9, w = -1/9;
(S2) Aer simulation of project (truth known): F(P4^) and w vs truth, coverage of intervals on 20 realizations.
Bootstrap checkpoint every 50 replicas (data/zc_boot_*.npz), resume. Result -> data/zero_cost.json."""
import sys, json, time
import numpy as np
from common_F import *

sys.path.insert(0, str(MUX))
import analysis as A
import design as P
import circuits as O
import simulation as S

OUT = DANE / "zero_cost.json"
log = log_to(LOGI / "zero_cost.log")
F_CERT = 0.1111111103          # DPS k=2 (theory_F.json), tight lower bound on F(rho_ico)
R_ICO = rho_ico_eksperyment()
P_RANGE = 4 * R_ICO
P_KER = np.eye(9) - P_RANGE
PS = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18]
E16 = np.zeros((16, 9))
for _a in range(3):
    for _b in range(3):
        E16[_a + 4 * _b, 3 * _a + _b] = 1
W16 = E16 @ (P_KER - F_CERT * np.eye(9)) @ E16.T
WVEC = np.real(np.einsum("ij,pji->p", W16, P.OPS)) / 16


def F_fast(K9, seeds, warm=None):
    """F_numeric + start from the given vector (quick repetitions in bootstrap)."""
    best = F_numeric(K9, starts=seeds, iters=200, seed=seeds)
    if warm is not None:
        T = K9.reshape(3, 3, 3, 3); b = warm[1]
        for _ in range(200):
            Ma = np.einsum("b,abcd,d->ac", b.conj(), T, b); a = np.linalg.eigh((Ma + Ma.conj().T) / 2)[1][:, 0]
            Mb = np.einsum("a,abcd,c->bd", a.conj(), T, a); w, U = np.linalg.eigh((Mb + Mb.conj().T) / 2); b = U[:, 0]
        best = min(best, float(w[0]))
    return best


WARM = F_numeric(P_KER, starts=200, return_vec=True)[1]


def state_parts(K, pj, slot_sets=None):
    e0, e1, Ainv = A.readout_cal(K, pj)
    F = A.slot_freqs(K, pj)
    E, Fm = A.slot_expect(F, Ainv, pj)
    return E, Ainv


def quantities(E, pj, slot_sets=None, full=True):
    out = {}
    for p in PS:
        e = A.mix_expect(E, pj, p, slot_sets)
        r16 = A.rho_from(e)
        r9u = A.code9(r16); tr = float(np.real(np.trace(r9u)))
        rc = r9u / tr; rc = (rc + rc.conj().T) / 2
        d = dict(tr=tr, lam_pt=float(np.linalg.eigvalsh(A.ptA9(rc)).min()),
                 w=float(np.real(np.trace(P_KER @ rc))) - F_CERT,
                 Wu=float(np.real(np.trace(W16 @ r16))))
        if p == 0.0 and full:
            P4, wv = range_proj(rc, rank=4)
            d["eig"] = wv.tolist()
            d["waga_poza4"] = float(wv[4:].sum())
            d["dP"] = float(np.linalg.norm(P4 - P_RANGE, 2))
            d["F4"] = F_fast(np.eye(9) - P4, 6, WARM)
            d["F4_dolna_lip"] = F_CERT - d["dP"]
            d["fid_zakres"] = float(np.real(np.trace(P_RANGE @ rc)))
        out[p] = d
    return out


def boot(K, pj, B, kind, seed, tag):
    ck = DANE / f"zc_boot_{tag}_{kind}.npz"
    keys = ["w", "lam_pt", "Wu"]
    rows = []
    if ck.exists():
        z = np.load(ck, allow_pickle=True); rows = list(z["rows"])
        log(f"  resume {ck.name}: {len(rows)}/{B}")
    rng = np.random.default_rng(seed + 1000 * len(rows) + (7 if kind == "2st" else 0))
    t0 = time.time()
    while len(rows) < B:
        Kb = A.resample(K, rng)
        sets = None
        if kind == "2st":
            sets = [list(rng.choice(pj.per_state[j], len(pj.per_state[j]), replace=True)) if j < 4 else pj.per_state[j]
                    for j in range(13)]
        E, _ = state_parts(Kb, pj)
        q = quantities(E, pj, sets)
        row = [q[0.0]["F4"], q[0.0]["dP"], q[0.0]["waga_poza4"]] + [q[p][k] for p in PS for k in keys]
        rows.append(row)
        if len(rows) % 50 == 0:
            atomic_npz(ck, rows=np.array(rows))
            log(f"    bootstrap {tag}/{kind} {len(rows)}/{B} [{time.time()-t0:.0f} s]")
    atomic_npz(ck, rows=np.array(rows))
    R = np.array(rows)
    names = ["F4", "dP", "waga_poza4"] + [f"{k}@{p}" for p in PS for k in keys]
    return {n: R[:, i] for i, n in enumerate(names)}


def hoeff_w(K, pj, p, Ainv):
    mv = pj.mvec
    try:
        pj.mvec = WVEC
        return A.hoeffding_ccnr(K, pj, p, Ainv)
    finally:
        pj.mvec = mv


def split_halves(K, rng):
    Ka = np.zeros_like(K)
    C, N, _ = K.shape
    for c in range(C):
        for t in range(N):
            Ka[c, t] = rng.multivariate_hypergeometric(K[c, t], K[c, t].sum() // 2)
    return Ka, K - Ka


def q5(K, pj, seed=11):
    rng = np.random.default_rng(seed)
    Ka, Kb = split_halves(K, rng)
    Ea, _ = state_parts(Ka, pj); Eb, Ainvb = state_parts(Kb, pj)
    e = A.mix_expect(Ea, pj, 0.0); r9 = A.code9(A.rho_from(e)); rc = r9 / np.trace(r9); rc = (rc + rc.conj().T) / 2
    P4, _ = range_proj(rc, rank=4)
    dP = float(np.linalg.norm(P4 - P_RANGE, 2)); Flb = F_CERT - dP
    W16b = E16 @ ((np.eye(9) - P4) - Flb * np.eye(9)) @ E16.T
    wv = np.real(np.einsum("ij,pji->p", W16b, P.OPS)) / 16
    eb = A.mix_expect(Eb, pj, 0.0)
    Wu = float(wv @ eb)
    mv = pj.mvec
    try:
        pj.mvec = wv; tau = A.hoeffding_ccnr(Kb, pj, 0.0, Ainvb)
    finally:
        pj.mvec = mv
    return dict(dP_A=dP, F_dolna_A=Flb, F_num_A=F_fast(np.eye(9) - P4, 20, WARM), Wu_B=Wu, tau_hoeff_B=tau,
                Wu_B_gorna=Wu + tau, certyfikat=bool(Wu + tau < 0), P4_A=P4)


def ideal_counts(design, n=10**6):
    V = np.load(MUX / "data" / "ensemble4.npz")["V"]
    nt = design["N"]
    rh = np.zeros((nt, 13, 16, 16), complex)
    for j in range(13):
        v = O.ideal_vector(j, V); rh[:, j] = np.outer(v, v.conj())
    ro = np.zeros((nt, 4))
    Pt, Pk = S.prob_table(rh, ro)
    # prob_table uses readout_A(0.6 eps, 1.4 eps) -> with eps = 0 no readout error
    return S.prob_circuits(design, Pt, Pk) * n


def truth_q(design, rh, pj):
    w = P.weights(0.0)
    r = np.zeros((16, 16), complex)
    for j in range(4):
        r += w[j] * np.mean([rh[pj.slot_tile[i], j] for i in pj.per_state[j]], axis=0)
    r9 = A.code9(r); rc = r9 / np.trace(r9)
    P4, wv = range_proj(rc, rank=4)
    return dict(F4=F_numeric(np.eye(9) - P4, starts=40), w=float(np.real(np.trace(P_KER @ rc))) - F_CERT,
                waga_poza4=float(wv[4:].sum()), dP=float(np.linalg.norm(P4 - P_RANGE, 2)))


def main():
    if OUT.exists() and "--force" not in sys.argv:
        log("cache istnieje:", OUT); return
    plan = json.load(open(MUX / "plan" / "plan.json")); design = plan["design"]
    pj = A.Proj(design)
    res = dict(uwaga="analiza eksploracyjna, poza planem analizy; F_cert z DPS k=2")
    # ---- S1: ideal counts expected
    Kid = ideal_counts(design)
    E, _ = state_parts(Kid, pj); q = quantities(E, pj)[0.0]
    log(f"[S1] idealne: eig {np.round(q['eig'][:6], 6)}, F4 = {q['F4']:.8f}, w = {q['w']:+.8f}, dP = {q['dP']:.1e}")
    if abs(q["F4"] - 1 / 9) > 1e-6 or abs(q["w"] + F_CERT) > 1e-6 or q["dP"] > 1e-6:
        raise SystemExit("ERROR S1: pipeline does not reproduce the ideal state")
    res["S1"] = dict(F4=q["F4"], w=q["w"], dP=q["dP"])
    # ---- S2: Aer simulation (tile states from the model), bootstrap interval coverage
    s2f = DANE / "zc_S2.json"
    if s2f.exists():
        res["S2"] = json.load(open(s2f))
    else:
        out = {}
        for scen in ("aer", "koher_kaf"):
            rh, ro = S.tile_states(design["tiles"], scen)
            tr = truth_q(design, rh, pj)
            Pt, Pk = S.prob_table(rh, ro); Pc = S.prob_circuits(design, Pt, Pk)
            cov = dict(F4=0, w=0); ests = []
            for rep in range(20):
                rng = np.random.default_rng(100 + rep)
                Ks = rng.multinomial(design["shots"], Pc.reshape(-1, 16)).reshape(Pc.shape)
                E, _ = state_parts(Ks, pj); q0 = quantities(E, pj)[0.0]
                bb = []
                for b in range(100):
                    Eb, _ = state_parts(A.resample(Ks, rng), pj); qb = quantities(Eb, pj)[0.0]
                    bb.append((qb["F4"], qb["w"]))
                bb = np.array(bb); sd = bb.std(0, ddof=1)
                for i, k in enumerate(("F4", "w")):
                    cov[k] += int(abs(q0[k] - tr[k]) <= 2 * sd[i])
                ests.append(dict(F4=q0["F4"], w=q0["w"], sdF4=sd[0], sdw=sd[1]))
            out[scen] = dict(prawda=tr, pokrycie_2sd={k: v / 20 for k, v in cov.items()},
                             F4_srednio=float(np.mean([e["F4"] for e in ests])), w_srednio=float(np.mean([e["w"] for e in ests])),
                             sdF4=float(np.mean([e["sdF4"] for e in ests])), sdw=float(np.mean([e["sdw"] for e in ests])))
            log(f"[S2] {scen}: true F4 {tr['F4']:.5f}, w {tr['w']:+.5f}; estimator mean F4 {out[scen]['F4_srednio']:.5f} "
                f"(sd {out[scen]['sdF4']:.5f}), w {out[scen]['w_srednio']:+.5f} (sd {out[scen]['sdw']:.5f}); "
                f"coverage 2sd F4 {out[scen]['pokrycie_2sd']['F4']:.2f}, w {out[scen]['pokrycie_2sd']['w']:.2f}")
            atomic_json(s2f, out)
        res["S2"] = out
    # ---- data
    K, h = A.load_counts(MUX / "results" / f"{JOB}.npz")
    if h != plan["plan_hash"]:
        raise SystemExit("BLAD: hash planu")
    E, Ainv = state_parts(K, pj)
    q = quantities(E, pj)
    q0 = q[0.0]
    log(f"[Q1] p = 0: spectrum rho_c {np.round(q0['eig'], 4)}; weight outside 4 = {q0['waga_poza4']:.4f}; "
        f"Tr[P_range rho_c] = {q0['fid_zakres']:.4f}")
    log(f"[Q2] F(P4^) = {q0['F4']:.5f} (ideal 1/9 = 0.11111); ||P4^ - P_range|| = {q0['dP']:.4f}; "
        f"F_lower (Lipschitz) = {q0['F4_dolna_lip']:.5f}")
    for p in PS:
        log(f"[Q3] p = {p:.2f}: w = {q[p]['w']:+.5f}, Wu = {q[p]['Wu']:+.5f}, lambda_min(PT) = {q[p]['lam_pt']:+.5f}")
    res["punkt"] = {str(p): v for p, v in q.items()}
    bs = boot(K, pj, 1000, "strz", 7, "data")
    b2 = boot(K, pj, 1000, "2st", 8, "data")
    tab = {}
    for p in PS:
        sw, sl = bs[f"w@{p}"].std(ddof=1), bs[f"lam_pt@{p}"].std(ddof=1)
        sw2, sl2 = b2[f"w@{p}"].std(ddof=1), b2[f"lam_pt@{p}"].std(ddof=1)
        tau = hoeff_w(K, pj, p, Ainv)
        tab[str(p)] = dict(w=q[p]["w"], sd_w=sw, z_w=-q[p]["w"] / sw, z_w_2st=-q[p]["w"] / sw2,
                           lam=q[p]["lam_pt"], sd_lam=sl, z_lam=q[p]["lam_pt"] / sl, z_lam_2st=q[p]["lam_pt"] / sl2,
                           Wu=q[p]["Wu"], tau_hoeff=tau, Wu_gorna_hoeff=q[p]["Wu"] + tau,
                           swiadek_scisly=bool(q[p]["Wu"] + tau < 0),
                           BE_5sigma=bool(-q[p]["w"] / sw >= 5 and q[p]["lam_pt"] / sl >= 5),
                           BE_5sigma_2st=bool(-q[p]["w"] / sw2 >= 5 and q[p]["lam_pt"] / sl2 >= 5))
        t = tab[str(p)]
        log(f"  p = {p:.2f}: z_w {t['z_w']:6.1f} (2-st. {t['z_w_2st']:5.1f}), z_lam {t['z_lam']:6.1f} (2-st. {t['z_lam_2st']:5.1f}); "
            f"Hoeffding Wu + tau = {t['Wu_gorna_hoeff']:+.4f} {'OK' if t['swiadek_scisly'] else 'NO'}; BE 5sigma: {t['BE_5sigma']}")
    res["tabela_p"] = tab
    res["Q2_boot"] = dict(F4=q0["F4"], sd_F4=float(bs["F4"].std(ddof=1)), sd_F4_2st=float(b2["F4"].std(ddof=1)),
                          F4_q025=float(np.quantile(bs["F4"], 0.025)), F4_q975=float(np.quantile(bs["F4"], 0.975)),
                          F4_q_5sig_dol=float(np.quantile(bs["F4"], 2.87e-3)),       # at B = 1000 only approximately
                          bias_boot=float(bs["F4"].mean() - q0["F4"]),
                          dP=q0["dP"], sd_dP=float(bs["dP"].std(ddof=1)),
                          waga_poza4=q0["waga_poza4"], sd_waga=float(bs["waga_poza4"].std(ddof=1)))
    log(f"[Q2] bootstrap: F4 = {q0['F4']:.5f} +- {res['Q2_boot']['sd_F4']:.5f} (2-st. {res['Q2_boot']['sd_F4_2st']:.5f}), "
        f"95 % [{res['Q2_boot']['F4_q025']:.5f}, {res['Q2_boot']['F4_q975']:.5f}], obciazenie boot {res['Q2_boot']['bias_boot']:+.5f}; "
        f"z(F4 > 0) = {q0['F4']/res['Q2_boot']['sd_F4']:.0f}")
    # ---- Q5
    r5 = q5(K, pj)
    P4A = r5.pop("P4_A")
    atomic_npz(DANE / "zc_P4_halfA.npz", P4=P4A)
    res["Q5"] = r5
    log(f"[Q5] kernel from half A: ||P4 - P_range|| = {r5['dP_A']:.4f}, F_lower = {r5['F_dolna_A']:.5f} (num {r5['F_num_A']:.5f}); "
        f"witness on half B: Wu = {r5['Wu_B']:+.5f}, + tau = {r5['Wu_B_gorna']:+.5f} -> {'CERTIFICATE' if r5['certyfikat'] else 'none'}")
    # ---- MLE p = 0 (point, rho >= 0)
    try:
        _, parts = A.estimate(K, pj, [0.0], return_parts=True)
        rm, nit = A.mle(parts["Fm"], pj, 0.0, pj.mult * design["shots"])
        r9 = A.code9(rm); rc = r9 / np.trace(r9); rc = (rc + rc.conj().T) / 2
        P4, wv = range_proj(rc, rank=4)
        res["MLE_p0"] = dict(eig=wv.tolist(), F4=F_fast(np.eye(9) - P4, 20, WARM), dP=float(np.linalg.norm(P4 - P_RANGE, 2)),
                             w=float(np.real(np.trace(P_KER @ rc))) - F_CERT, lam_pt=float(np.linalg.eigvalsh(A.ptA9(rc)).min()),
                             iteracje=nit)
        log(f"[MLE] p = 0: spectrum {np.round(wv, 4)}, F4 = {res['MLE_p0']['F4']:.5f}, w = {res['MLE_p0']['w']:+.5f}, "
            f"lambda_min(PT) = {res['MLE_p0']['lam_pt']:+.5f}")
    except Exception as ex:
        raise SystemExit(f"BLAD MLE: {ex}")
    atomic_json(OUT, res)
    log("->", OUT)


if __name__ == "__main__":
    main()
