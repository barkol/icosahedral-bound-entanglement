"""Analysis of the multiplexed BE experiment (see README.md, data/plan_record.json).

Input: plan/plan.json (design) + counts K[c, t, x] (circuit c, tile t, outcome x = sum_k bit(4t+k) 2^k)
from results/<job_id>.npz (plan.py --odbierz) or from a simulation (--sym SCEN).
Steps:
 1. Readout calibration per tile from the 'kal' circuits of the same job: per qubit e0 = P(1|0), e1 = P(0|1);
    assignment matrix = tensor product, its inverse applied to the frequencies of every slot.
 2. Slot (b, t): frequencies summed over the occurrences of a setting -> mitigated -> <P> (256 Pauli strings; for strings
    compatible with several settings, average weighted by the number of shots).
 3. State: equal-weight average over the slots of a state; mixture rho_bar: weights (1-p)/4 (members), p/9 (code states), p from the analysis plan.
 4. rho^ = sum <P> P / 16 (linear); code filter -> rho_c; statistics:
      W   = Tr[M rho^] / Tr[Pi rho^]   (CCNR witness of the filtered state; separable <= 1),
      lam = lambda_min(rho_c^Gamma)    (PPT of the filtered state).
    Variant rho >= 0: MLE (RrhoR) on the mitigated, summed distributions of the mixture (81 settings).
 5. Uncertainty: bootstrap (a) over shots: K* ~ Multinomial(n, K/n) for every (circuit, tile), calibration included
    -- PRIMARY (rho_bar is defined on the actual tiles); (b) two-stage: in addition, resampling of the slots
    of a member with replacement within the member (population of tiles) -- additional, conservative.
 z_CCNR = (W - 1)/sd*, z_PPT = lam/sd*; decision: both >= 5 (one-sided) in bootstrap (a); MLE and (b) reported.
 6. Strict variant: Hoeffding for Tr[M rho^] (conditional on the readout calibration): lower bound at level 1 - 2.87e-7;
    PPT: Frobenius bound from Hoeffding + Weyl (known in advance not to certify at this budget; reported).
 7. Consistency of the tiles: fidelity of every member slot (from its own tomography), chi^2 test of homogeneity within
    a member (sd from the bootstrap); jackknife (without tile t) for W and lam; spread of the readout calibration.
Usage: analysis.py --wyniki results/<job>.npz [-B 1000]  |  analysis.py --sym aer [--sekundy 100] (test on a simulation)."""
import argparse, json, sys, time
import numpy as np
from common import DANE, PLAN, WYNIKI, atomic_json, log_to, LOGI
import design as P
import circuits as O

Z5 = 5.0
ALPHA5 = 2.866515718791939e-07          # jednostronne 5 sigma


# ------------------------------------------------------------------------------------------------- project structures
class Proj:
    def __init__(self, design):
        self.d = design
        self.N = design["N"]; self.L = design["L"]
        self.circ = design["circuits"]
        self.C = len(self.circ)
        self.slot_idx, self.per_state = P.slot_index(design)
        self.nslots = len(design["slots"])
        self.slot_tile = np.array([s["t"] for s in design["slots"]])
        self.slot_state = np.array([s["state"] for s in design["slots"]])
        # assignment matrix: (circuit, tile) -> (slot, setting) or calibration
        self.tomo_c, self.tomo_t, self.tomo_slot, self.tomo_set = [], [], [], []
        self.kal_c, self.kal_t, self.kal_pat = [], [], []
        for c, ci in enumerate(self.circ):
            for t, sl in enumerate(ci["tiles"]):
                if sl[0] == "tomo":
                    self.tomo_c.append(c); self.tomo_t.append(t)
                    self.tomo_slot.append(self.slot_idx[(ci["b"], t)]); self.tomo_set.append(sl[2])
                    assert design["slots"][self.slot_idx[(ci["b"], t)]]["state"] == sl[1]
                else:
                    self.kal_c.append(c); self.kal_t.append(t); self.kal_pat.append(sl[1])
        for a in ("tomo_c", "tomo_t", "tomo_slot", "tomo_set", "kal_c", "kal_t"):
            setattr(self, a, np.array(getattr(self, a)))
        self.mult = np.array(design["mult"], float)
        G = P.COMPAT * self.mult[None, :]
        self.G = G / G.sum(1, keepdims=True)                          # 256 x 81
        self.M16, self.S1 = P.ccnr_M16()
        self.mvec = np.real(np.einsum("ij,pji->p", self.M16, P.OPS)) / 16   # W_u = sum_P mvec_P <P>
        self.Pi = np.diag([1.0 if x in O.CODE9 else 0.0 for x in range(16)])
        self.pivec = np.real(np.einsum("ij,pji->p", self.Pi, P.OPS)) / 16
        self.kal_bits = np.array([[int(ch) for ch in pat] for pat in self.kal_pat]) if len(self.kal_pat) else None


# ------------------------------------------------------------------------------------------------- estymatory
def readout_cal(K, pj):
    """-> e0, e1 (N x 4), Ainv (N x 16 x 16)."""
    N = pj.N
    n01 = np.zeros((N, 4)); n0 = np.zeros((N, 4)); n10 = np.zeros((N, 4)); n1 = np.zeros((N, 4))
    bits = (np.arange(16)[:, None] >> np.arange(4)[None, :]) & 1                 # 16 x 4
    for c, t, pb in zip(pj.kal_c, pj.kal_t, pj.kal_bits):
        k = K[c, t]
        read1 = k @ bits                                                     # number of reads 1 per qubit
        tot = k.sum()
        for q in range(4):
            if pb[q] == 0:
                n01[t, q] += read1[q]; n0[t, q] += tot
            else:
                n10[t, q] += tot - read1[q]; n1[t, q] += tot
    e0 = n01 / n0; e1 = n10 / n1
    Ainv = np.empty((N, 16, 16))
    for t in range(N):
        A = np.array([[1.]])
        for q in reversed(range(4)):
            Aq = np.array([[1 - e0[t, q], e1[t, q]], [e0[t, q], 1 - e1[t, q]]])
            A = np.kron(A, Aq)
        Ainv[t] = np.linalg.inv(A)
    return e0, e1, Ainv


def slot_freqs(K, pj):
    """-> F (nslots x 81 x 16) frequencies summed over occurrences of the setting (each slot has the same multiplicity)."""
    F = np.zeros((pj.nslots, 81, 16))
    np.add.at(F, (pj.tomo_slot, pj.tomo_set), K[pj.tomo_c, pj.tomo_t])
    n = F.sum(2, keepdims=True)
    return F / n


def slot_expect(F, Ainv, pj):
    Fm = np.einsum("nij,nsj->nsi", Ainv[pj.slot_tile], F)               # zmitygowane
    X = Fm @ P.PAR.T                                                     # nslots x 81 x 256
    return np.einsum("ps,nsp->np", pj.G, X), Fm


def mix_expect(E, pj, p, slot_sets=None):
    w = P.weights(p)
    e = np.zeros(256)
    for j in range(13):
        idx = pj.per_state[j] if slot_sets is None else slot_sets[j]
        e += w[j] * E[idx].mean(0)
    return e


def rho_from(e):
    return np.tensordot(e, P.OPS, axes=1) / 16


def code9(r16):
    r9 = np.zeros((9, 9), complex)
    ab = [(a, b) for a in range(3) for b in range(3)]
    for i, (a, b) in enumerate(ab):
        for j, (c, d) in enumerate(ab):
            r9[i, j] = r16[a + 4 * b, c + 4 * d]
    return r9


def ptA9(r9):
    return r9.reshape(3, 3, 3, 3).transpose(2, 1, 0, 3).reshape(9, 9)


def stats_rho(r16, pj):
    r9 = code9(r16)
    tr = float(np.real(np.trace(r9)))
    Wu = float(np.real(np.trace(pj.M16 @ r16)))
    lam = float(np.linalg.eigvalsh(ptA9(r9 / tr)).min())
    lam_u = float(np.linalg.eigvalsh(ptA9(r9)).min())
    return dict(W=Wu / tr, Wu=Wu, tr_code=tr, lam=lam, lam_unnorm=lam_u)


def estimate(K, pj, ps, return_parts=False, slot_sets=None):
    e0, e1, Ainv = readout_cal(K, pj)
    F = slot_freqs(K, pj)
    E, Fm = slot_expect(F, Ainv, pj)
    out = {}
    for p in ps:
        e = mix_expect(E, pj, p, slot_sets)
        out[p] = stats_rho(rho_from(e), pj)
    if return_parts:
        return out, dict(e0=e0, e1=e1, Ainv=Ainv, F=F, E=E, Fm=Fm)
    return out


# ------------------------------------------------------------------------------------------------- MLE
def rot_mats():
    H = np.array([[1, 1], [1, -1]]) / np.sqrt(2); Sd = np.diag([1, -1j])
    R = {"X": H, "Y": H @ Sd, "Z": np.eye(2)}
    out = []
    for s in O.SETTINGS:
        U = np.array([[1.]])
        for k in reversed(range(4)):
            U = np.kron(U, R[s[k]])
        out.append(U)
    return np.array(out)


ROT = rot_mats()


def mle(Fm_slots, pj, p, n_per_setting, iters=3000, tol=1e-10, rho0=None):
    """RrhoR (with smoothing) on summed mixture distributions q_s (weighted, clipped to >= 0)."""
    w = P.weights(p)
    q = np.zeros((81, 16))
    for j in range(13):
        q += w[j] * Fm_slots[pj.per_state[j]].mean(0)
    q = np.clip(q, 0, None); q /= q.sum(1, keepdims=True)
    f = q * n_per_setting[:, None]
    f /= f.sum()
    psi = ROT.conj()                                                     # <x|U_s : rows
    rho = np.eye(16, dtype=complex) / 16 if rho0 is None else rho0.copy()
    for it in range(iters):
        pr = np.real(np.einsum("sxi,ij,sxj->sx", psi, rho, psi.conj()))
        ratio = np.where(pr > 1e-15, f / np.maximum(pr, 1e-15), 0.0)
        R = np.einsum("sx,sxi,sxj->ij", ratio, psi.conj(), psi)
        Rd = (np.eye(16) + 0.5 * R) / 1.5                                 # smoothing (monotonic convergence)
        new = Rd @ rho @ Rd
        new /= np.trace(new)
        if np.abs(new - rho).max() < tol:
            rho = new; break
        rho = new
    return (rho + rho.conj().T) / 2, it + 1


# ------------------------------------------------------------------------------------------------- bootstrap
def resample(K, rng):
    C, N, _ = K.shape
    flat = K.reshape(C * N, 16)
    n = flat.sum(1)
    out = rng.multinomial(n, flat / n[:, None])
    return out.reshape(C, N, 16)


def bootstrap(K, pj, ps, B, rng, dwustopniowy=False, log=None, ckpt=None):
    vals = {p: dict(W=[], lam=[], Wu=[]) for p in ps}
    t0 = time.time()
    for b in range(B):
        Kb = resample(K, rng)
        sets = None
        if dwustopniowy:
            sets = [list(rng.choice(pj.per_state[j], len(pj.per_state[j]), replace=True)) if j < 4 else pj.per_state[j]
                    for j in range(13)]
        r = estimate(Kb, pj, ps, slot_sets=sets)
        for p in ps:
            for k in ("W", "lam", "Wu"):
                vals[p][k].append(r[p][k])
        if log and (b + 1) % 200 == 0:
            log(f"    bootstrap {'2-st.' if dwustopniowy else 'strz.'} {b + 1}/{B} [{time.time() - t0:.0f} s]")
    return {p: {k: np.array(v) for k, v in d.items()} for p, d in vals.items()}


# ------------------------------------------------------------------------------------------------- tight variant
def hoeffding_ccnr(K, pj, p, Ainv, alpha=ALPHA5):
    """Lower bound Tr[M rho] (Hoeffding per shot; conditional on Ainv). Each shot slot sigma in setting s
    contributes w_sigma * c_{sigma,s}(x) / n_{sigma,s}."""
    w = P.weights(p)
    n_set = np.zeros((pj.nslots, 81))
    np.add.at(n_set, (pj.tomo_slot, pj.tomo_set), K[pj.tomo_c, pj.tomo_t].sum(1))
    # c_{sigma,s}(x) = sum_P mvec_P G[P,s] (Ainv^T par_P)(x)
    S2 = 0.0
    for sg in range(pj.nslots):
        j = pj.slot_state[sg]; ws = w[j] / len(pj.per_state[j])
        A = Ainv[pj.slot_tile[sg]]
        c = np.einsum("p,ps,px->sx", pj.mvec, pj.G, P.PAR @ A)          # 81 x 16
        rng_ = c.max(1) - c.min(1)
        S2 += np.sum((ws * rng_) ** 2 / n_set[sg])
    tau = np.sqrt(np.log(1 / alpha) * S2 / 2)
    return float(tau)


def hoeffding_frobenius(K, pj, p, Ainv, alpha=ALPHA5):
    w = P.weights(p)
    n_set = np.zeros((pj.nslots, 81))
    np.add.at(n_set, (pj.tomo_slot, pj.tomo_set), K[pj.tomo_c, pj.tomo_t].sum(1))
    S2 = np.zeros(256)
    for sg in range(pj.nslots):
        j = pj.slot_state[sg]; ws = w[j] / len(pj.per_state[j])
        A = Ainv[pj.slot_tile[sg]]
        PA = P.PAR @ A                                                    # 256 x 16
        rng_ = PA.max(1) - PA.min(1)                                      # range for shot on string P
        S2 += (ws * rng_) ** 2 * np.sum(pj.G ** 2 / np.maximum(n_set[sg], 1)[None, :], 1)
    a_each = alpha / 255
    tau = np.sqrt(np.log(2 / a_each) * S2[1:] / 2)
    return float(np.sqrt(np.sum(tau ** 2)) / 4)


# ------------------------------------------------------------------------------------------------- Bernstein macierzowy
def _QP():
    """Q_P = Pi (P/16)^Gamma_A Pi in the 9x9 code basis (Gamma_A: Y on qubits A flips sign)."""
    Q = np.zeros((256, 9, 9), complex)
    for i, Ps in enumerate(P.PSTR):
        sgn = (-1) ** sum(1 for q in (0, 1) if Ps[q] == "Y")
        Q[i] = code9(sgn * P.OPS[i]) / 16
    return Q


QP = _QP()


def bernstein_tau(sigma2, L, d, alpha):
    """Tropp (2012) Bernstein macierzowy: P(lambda_max(sum Z) >= tau) <= d exp(-tau^2/2 / (sigma2 + L tau/3)) = alpha."""
    a = np.log(d / alpha)
    return float(L * a / 3 + np.sqrt((L * a / 3) ** 2 + 2 * sigma2 * a))


# ------------------------------------------------------------------------------------------------- tile consistency
def slot_fidelity(E, pj):
    V = np.load(DANE / "ensemble4.npz")["V"]
    out = np.zeros(pj.nslots)
    for sg in range(pj.nslots):
        v = O.ideal_vector(int(pj.slot_state[sg]), V)
        r = rho_from(E[sg])
        out[sg] = float(np.real(v.conj() @ r @ v))
    return out


def jackknife_tiles(K, pj, p, parts):
    """Without tile t: slots of tile t removed; state without slots (code state) -> entire test (marked) is skipped."""
    E = parts["E"]
    res = []
    for t in range(pj.N):
        sets = []
        ok = True
        for j in range(13):
            s = [i for i in pj.per_state[j] if pj.slot_tile[i] != t]
            if not s:
                ok = False; s = pj.per_state[j]
            sets.append(s)
        e = mix_expect(E, pj, p, sets)
        st = stats_rho(rho_from(e), pj)
        res.append(dict(t=t, W=st["W"], lam=st["lam"], pelny=ok))
    return res


# ------------------------------------------------------------------------------------------------- calosc
def analyse(K, design, p, B=1000, seed=7, log=print, mle_on=True, B2=None):
    pj = Proj(design)
    ps = [p]
    est, parts = estimate(K, pj, ps, return_parts=True)
    pt = est[p]
    log(f"  liniowa: W = {pt['W']:.5f} (Wu {pt['Wu']:.5f}, Tr kod {pt['tr_code']:.4f}), lambda_min(rho_c^G) = {pt['lam']:.5f}")
    rng = np.random.default_rng(seed)
    bs = bootstrap(K, pj, ps, B, rng, False, log)[p]
    sdW, sdL = bs["W"].std(ddof=1), bs["lam"].std(ddof=1)
    zW, zL = (pt["W"] - 1) / sdW, pt["lam"] / sdL
    q_lo = dict(W=float(np.quantile(bs["W"], ALPHA5)) if B >= 5000 else None)
    log(f"  bootstrap po strzalach (B={B}): sd W {sdW:.5f}, sd lam {sdL:.5f} -> z_CCNR {zW:.2f}, z_PPT {zL:.2f}")
    bs2 = bootstrap(K, pj, ps, B2 or B, np.random.default_rng(seed + 1), True, log)[p]
    sdW2, sdL2 = bs2["W"].std(ddof=1), bs2["lam"].std(ddof=1)
    zW2, zL2 = (pt["W"] - 1) / sdW2, pt["lam"] / sdL2
    log(f"  two-step bootstrap (tiles + shots): z_CCNR {zW2:.2f}, z_PPT {zL2:.2f}")
    tauW = hoeffding_ccnr(K, pj, p, parts["Ainv"])
    frob = hoeffding_frobenius(K, pj, p, parts["Ainv"])
    import strict as R
    comp = R.components(K, pj, p)
    cert = R.certify(comp)
    lam_u = pt["lam_unnorm"]
    for v, opis in (("emp", "STRICT from data"), ("wst", "inserted variance"), ("naj", "worst variance")):
        c = cert[v]
        log(f"  Bernstein [{opis}]: PPT lam_u {cert['lam_hat_u']:.5f} -> lower {c['lam_dolna']:+.5f} (tau_S {c['tau_S']:.5f}, "
            f"tau_9 {c['tau_9']:.5f}) {'OK' if c['ppt'] else 'NO'}; CCNR Wu - tau = {c['Wu_dolna']:.5f} {'OK' if c['ccnr'] else 'NIE'}")
    log(f"  (Hoeffding CCNR: Wu - tau = {pt['Wu'] - tauW:.5f}; Frobenius+Hoeffding PPT: lam_u - ||D||_F = {lam_u - frob:.4f})")
    res = dict(p=p, liniowa=pt, boot_strzaly=dict(B=B, sd_W=sdW, sd_lam=sdL, z_CCNR=zW, z_PPT=zL,
                                                    mean_W=float(bs["W"].mean()), mean_lam=float(bs["lam"].mean())),
               boot_dwustopniowy=dict(B=B2 or B, sd_W=sdW2, sd_lam=sdL2, z_CCNR=zW2, z_PPT=zL2),
               scisle=dict(alpha=ALPHA5, bernstein=cert, hoeffding_tau_Wu=tauW, Wu_dolna_hoeffding=pt["Wu"] - tauW,
                           frobenius_bound=frob, lam_u_minus_frob=lam_u - frob,
                           ccnr_cert_scisly=bool(cert["emp"]["ccnr"]), ppt_cert_scisly=bool(cert["emp"]["ppt"]),
                           uwagi="strict = matrix Bernstein with variance from data (Weissman L1 + Clopper-Pearson), conditional on shot independence; readout calibration linearized (second-order remainder added)"))
    if mle_on:
        nps = pj.mult * design["shots"]
        rm, nit = mle(parts["Fm"], pj, p, nps)
        sm = stats_rho(rm, pj)
        # MLE uncertainty: bootstrap per shot (smaller, MLE more expensive)
        Bm = min(B, 100); rngm = np.random.default_rng(seed + 2); mw, ml = [], []
        for _ in range(Bm):
            Kb = resample(K, rngm)
            _, pb = estimate(Kb, pj, ps, return_parts=True)
            r_, _ = mle(pb["Fm"], pj, p, nps, iters=1500, tol=1e-9, rho0=rm)
            s_ = stats_rho(r_, pj); mw.append(s_["W"]); ml.append(s_["lam"])
        res["mle"] = dict(stats=sm, iteracje=nit, B=Bm, sd_W=float(np.std(mw, ddof=1)), sd_lam=float(np.std(ml, ddof=1)),
                          z_CCNR=(sm["W"] - 1) / np.std(mw, ddof=1), z_PPT=sm["lam"] / np.std(ml, ddof=1))
        log(f"  MLE (rho>=0, {nit} it.): W = {sm['W']:.5f}, lam = {sm['lam']:.5f} -> z_CCNR {res['mle']['z_CCNR']:.2f}, "
            f"z_PPT {res['mle']['z_PPT']:.2f} (B={Bm})")
    # tile consistency
    fid = slot_fidelity(parts["E"], pj)
    # sd wiernosci slotu z bootstrapu po strzalach (maly)
    rngf = np.random.default_rng(seed + 3); fb = []
    for _ in range(min(B, 200)):
        _, pb = estimate(resample(K, rngf), pj, ps, return_parts=True)
        fb.append(slot_fidelity(pb["E"], pj))
    fsd = np.std(fb, axis=0, ddof=1)
    het = []
    from scipy.stats import chi2
    for j in range(4):
        idx = pj.per_state[j]
        f, s = fid[idx], fsd[idx]
        wts = 1 / s ** 2; m = np.sum(wts * f) / wts.sum()
        x2 = float(np.sum(wts * (f - m) ** 2)); dof = len(idx) - 1
        het.append(dict(czlon=j, n_slotow=len(idx), F_srednia=float(m), F_min=float(f.min()), F_max=float(f.max()),
                        chi2=x2, dof=dof, p_value=float(chi2.sf(x2, dof)),
                        kafelki=[int(pj.slot_tile[i]) for i in idx]))
        log(f"  member {j}: F slots {f.min():.4f}..{f.max():.4f} (average {m:.4f}), chi2/dof = {x2:.1f}/{dof}, "
            f"p = {chi2.sf(x2, dof):.2g}")
    jk = jackknife_tiles(K, pj, p, parts)
    jW = np.array([r["W"] for r in jk]); jL = np.array([r["lam"] for r in jk])
    log(f"  screwdriver (without tile): W {jW.min():.5f}..{jW.max():.5f}, lam {jL.min():.5f}..{jL.max():.5f}")
    res["spojnosc"] = dict(F_slotow=fid.tolist(), F_slotow_sd=fsd.tolist(), jednorodnosc=het, scyzoryk=jk,
                           odczyt_e0=parts["e0"].tolist(), odczyt_e1=parts["e1"].tolist())
    dec = (zW >= Z5) and (zL >= Z5)
    res["decyzja"] = dict(regula="z_CCNR >= 5 and z_PPT >= 5 (bootstrap after shots, linear estimator)", BE=bool(dec),
                          scisle_BE=bool(cert["emp"]["ccnr"] and cert["emp"]["ppt"]),
                          scisle_BE_wstawiona=bool(cert["wst"]["ccnr"] and cert["wst"]["ppt"]))
    log(f"  DECISION (planned rule): {'BE demonstrated' if dec else 'BE NOT demonstrated'} (z_CCNR {zW:.2f}, z_PPT {zL:.2f}); "
        f"strict certificate (Bernstein, data): {'YES' if res['decyzja']['scisle_BE'] else 'NO'}")
    return res


def load_counts(path):
    d = np.load(path, allow_pickle=False)
    return d["K"], d["plan_hash"].item() if "plan_hash" in d else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wyniki", help="results/<job_id>.npz (K, plan_hash)")
    ap.add_argument("--sym", help="simulation scenario: aer | pesym | koher | koher_kaf (pipeline test)")
    ap.add_argument("--sekundy", type=float, default=0, help="--sym: budzet (0 = plan)")
    ap.add_argument("-B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--bez-mle", action="store_true")
    a = ap.parse_args()
    plan = json.load(open(PLAN / "plan.json"))
    prer = json.load(open(DANE / "plan_record.json"))
    if prer["plan_hash"] != plan["plan_hash"]:
        raise SystemExit("ERROR: plan_record refers to a different plan")
    p = prer["p"]
    design = plan["design"]
    if a.wyniki:
        K, h = load_counts(a.wyniki)
        if h != plan["plan_hash"]:
            raise SystemExit(f"ERROR: results for plan {h}, plan {plan['plan_hash']}")
        tag = a.wyniki.split("/")[-1].replace(".npz", "")
    elif a.sym:
        import simulation as S
        K, truth = S.synthetic_counts(design, a.sym, a.sekundy or None, seed=a.seed)
        tag = f"sym_{a.sym}_{int(a.sekundy) or 'plan'}"
    else:
        raise SystemExit("provide --results or --sym")
    if K.shape != (len(design["circuits"]), design["N"], 16):
        raise SystemExit(f"BLAD: ksztalt K {K.shape}")
    log = log_to(LOGI / f"analysis_{tag}.log")
    log(f"analysis {tag}: plan {plan['plan_hash'][:12]}, p = {p} (analysis plan), N = {design['N']}, B = {a.B}")
    res = analyse(K, design, p, B=a.B, seed=a.seed, log=log, mle_on=not a.bez_mle)
    if a.sym:
        res["prawda"] = truth
        log(f"  prawda (rho_bar): W = {truth['W']:.5f}, lam = {truth['lam']:.5f}")
    res.update(plan_hash=plan["plan_hash"], zrodlo=tag)
    atomic_json(WYNIKI / f"analysis_{tag}.json", res)
    log(f"-> results/analysis_{tag}.json")


if __name__ == "__main__":
    main()
