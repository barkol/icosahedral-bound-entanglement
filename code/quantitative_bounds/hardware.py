"""Hello (b): certified lower bounds of entanglement measures for the BE experiment on ibm_aachen (job db0cks6p9f3c73dakfeg).

Inputs (read-only):
  gap_witness/data/zero_cost.json        -- point estimates of omega(p), tr(p), Wu(p), Hoeffding;
  gap_witness/data/zc_boot_data_{strz,2st}.npz -- bootstrap (B = 1000) columns w@p, lam@p, Wu@p;
  two_copy_experiment/results/analysis_data_db12j6p4b8bs73aaofa0.json -- F^ of the protocol (context only).
  single_copy_experiment (analysis.py) -- MLE reconstruction rho_c(0.14) for comparison with DPS-2 (optional).
Logic: F = F(P_range) = 1/9 exactly (theory + DPS-2 0.1111111093); data provide only omega. All bounds are
monotonically decreasing in omega, so the upper bound on omega_u gives lower bounds on the confidence of measures at the same level.
Result: data/hardware.json. Environment: python (qiskit) for part of MLE; rest pure numpy.
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
W = HERE.parent
sys.path.insert(0, str(HERE)); sys.dont_write_bytecode = True
from bounds import all_bounds, b_EG, b_ER

F = 1 / 9
F_CERT = 0.1111111103            # constant used in zk (column w = omega - F_CERT)
ZK = W / "gap_witness" / "data"
PS = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18]
z = json.load(open(ZK / "zero_cost.json"))
boot = {k: np.load(ZK / f"zc_boot_data_{k}.npz")["rows"] for k in ("strz", "2st")}
names = ["F4", "dP", "waga_poza4"] + [f"{k}@{p}" for p in PS for k in ("w", "lam_pt", "Wu")]
col = {n: i for i, n in enumerate(names)}
ALPHA5 = 2.866515718791939e-07


def q4(Fv, w, tr=1.0):
    """bounds for a 2-qubit state (tr = 1) or a 4-qubit state without post-selection (tr = Tr(Pi rho))."""
    b = all_bounds(Fv, w, 4, 9)
    mW = tr * max(0.0, Fv - w)                      # -Tr(W' rho), W' = Pi((1-F)I - P)Pi, spectrum [-F, 1-F] ∪ {0}
    if tr == 1.0:
        return b
    return dict(D_tr=mW, R_g=mW / (1 - Fv), R_r=mW * 16 / (5 - 9 * Fv), BSA_ent_min=mW / Fv,
                E_R=tr * b_ER(Fv, w), E_G=tr * b_EG(Fv, w))


out = dict(F=F, uwaga="F from theory (exactly 1/9); data give omega; bounds monotonic in omega")
rows = {}
for p in PS:
    pt = z["punkt"][f"{p}" if f"{p}" in z["punkt"] else str(p)]
    tab = z["tabela_p"][str(p) if str(p) in z["tabela_p"] else f"{p}"]
    w0 = pt["w"] + F_CERT; tr = pt["tr"]
    ws = {k: boot[k][:, col[f"w@{p}"]] + F_CERT for k in boot}
    sd = {k: float(np.std(ws[k], ddof=1)) for k in ws}
    # upper bound on omega: (i) 5σ bootstrap two-step; (ii) Hoeffding (from table: Wu + tau >= Tr(W'rho) upper)
    w_u_2st = w0 + 5 * sd["2st"]
    w_u_strz = w0 + 5 * sd["strz"]
    # Hoeffding gives upper bounds on Tr[Pi(P_K - F I)Pi rho] = tr (omega - F) => omega - F <= hoeff / tr; tr <= 1 and
    # hoeff < 0 => omega <= F + hoeff (conservative, without dividing by tr)
    hoeff = tab["Wu_gorna_hoeff"] + (F - F_CERT) * tr     # conversion to F = 1/9 (change < 1e-9)
    w_u_hoeff = F + hoeff
    r = dict(p=p, omega=w0, tr=tr, sd_strz=sd["strz"], sd_2st=sd["2st"], lam_pt=pt["lam_pt"],
             omega_u_5sd_strz=w_u_strz, omega_u_5sd_2st=w_u_2st, omega_u_hoeff=w_u_hoeff,
             punkt=q4(F, w0), u5_2st=q4(F, w_u_2st), u_hoeff=q4(F, w_u_hoeff),
             punkt_4q=q4(F, w0, tr), hoeff_4q=dict(D_tr=max(0, -hoeff), R_g=max(0, -hoeff) / (1 - F),
                                                   R_r=max(0, -hoeff) * 16 / (5 - 9 * F), BSA_ent_min=max(0, -hoeff) / F),
             p_eff=9 * w0 / 5)
    # bootstrap distribution of distance bound (percentiles)
    for k in ws:
        Db = np.clip(F - ws[k], 0, None)
        r[f"D_tr_boot_{k}_q0.05"] = float(np.quantile(Db, 0.05))
        r[f"D_tr_boot_{k}_min"] = float(Db.min())
    rows[str(p)] = r
out["p"] = rows
# Bernstein (article, additional results): Tr(M rho_bar) >= 1.0077 => omega <= (2/3)(7/6 - 1.0077)
w_b = 2 / 3 * (7 / 6 - 1.0077)
out["bernstein_p0.14"] = dict(omega_u=w_b, granice=q4(F, w_b))
# variant with subspace from data (p = 0, half A/B): witness -0.0308, Hoeffding <= -0.0242, F_lb = 0.0527
out["podprzestrzen_z_danych_p0"] = dict(witness=-0.0308, hoeff=-0.0242, F_lb=0.0527,
                                         D_tr_min=0.0242, R_g_min=0.0242 / (1 - 0.0527))
# protokol F^ (kontekst)
pf = json.load(open(W / "two_copy_experiment" / "results" / "analysis_data_db12j6p4b8bs73aaofa0.json"))
Fh = pf["estymaty"]["P0"]["F"]; sF = pf["sd_boot"]["P0"]; sF2 = pf["sd_dwustopniowe"]["P0"]
out["protokol"] = dict(F_hat=Fh, sd_boot=sF, sd_2st=sF2,
                       uwaga="F^ = 1 - m1^2/m2 in one probe with equal spectrum: estimate of the UPPER bound of the target range gap, not the lower; not included in the certificate",
                       hipotetycznie_F_minus_5sd=Fh - 5 * sF, hipotetycznie_F_minus_5sd_2st=Fh - 5 * sF2,
                       zgodnosc_z_1_9_sigma=(Fh - F) / sF)

def _try(f, *a):
    try:
        return f(*a)
    except Exception:
        return float('nan')


# --- optional: MLE rho_c(0.14) and comparison with DPS-2 (environment with qiskit)
try:
    MUX = W / "single_copy_experiment"
    from bounds import sdp_trace_distance, sdp_Rg, sdp_Rr, sdp_maxfid, sdp_bsa_sep, inner_measures
    rc = np.load(HERE / "data" / "rho_c_mle_p014.npy")          # z mle_rho.py (env ml)
    imag_max = float(np.abs(np.imag(rc)).max())
    rc = np.real(rc); rc = (rc + rc.T) / 2; trm = 1.0   # Re rho: SEP invariant under conjugation => D(Re rho) <= D(rho)
    # basis: code index 3a + b as in ensemble4.npz (checked by omega)
    R_ICO = np.load(MUX / "data" / "ensemble4.npz")["rho"].real
    PK = np.eye(9) - 4 * R_ICO
    wm = float(np.trace(PK @ rc))
    rc_r = rc
    mle = dict(omega=wm, imag_max=imag_max, uwaga='SDP on Re(rho); lower bounds of DPS also apply to rho',
               nasze=q4(F, wm),
               dps2=dict(D_tr=_try(sdp_trace_distance, rc_r, "dps2"), R_g=_try(sdp_Rg, rc_r, "dps2"),
                         R_r=_try(sdp_Rr, rc_r, "dps2"), EG=1 - _try(sdp_maxfid, rc_r, "dps2"),
                         BSA_sep=_try(sdp_bsa_sep, rc_r, "dps2")),
               lam_min_ptA=float(np.linalg.eigvalsh(rc_r.reshape(3, 3, 3, 3).transpose(2, 1, 0, 3).reshape(9, 9)).min()))
    mle["inner"] = inner_measures(rc_r, np.random.default_rng(5), rounds=100)
    out["mle_p0.14"] = mle
except Exception as e:  # noqa
    import traceback
    out["mle_p0.14"] = dict(blad=traceback.format_exc()[-600:])

json.dump(out, open(HERE / "data" / "hardware.json", "w"), indent=1, default=float)
r = rows["0.14"]
print("p=0.14 omega=%.5f sd_strz=%.5f sd_2st=%.5f tr=%.4f p_eff=%.4f" % (r["omega"], r["sd_strz"], r["sd_2st"], r["tr"], r["p_eff"]))
for k in ("punkt", "u5_2st", "u_hoeff"):
    print(k, {a: round(b, 5) for a, b in r[k].items()})
print("4q point", {a: round(b, 5) for a, b in r["punkt_4q"].items()}); print("4q hoeff", {a: round(b, 5) for a, b in r["hoeff_4q"].items()})
print("bernstein", out["bernstein_p0.14"]); print("protokol", out["protokol"])
print("mle", json.dumps(out["mle_p0.14"], default=float)[:1500])
