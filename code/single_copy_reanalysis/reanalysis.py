"""Reanalysis of the single-copy job db0cks6p9f3c73dakfeg (ibm_aachen): two-stage bootstrap with tile exclusions, the witness
evaluated with the six local projectors, and the leave-one-tile-out table (section "Certification on ibm_aachen", figure 2c,d).
Uses the estimators of code/single_copy_numbers/lib unchanged. Bootstraps: shot (seed 7) and two-stage (seed 8 for the full
set, as in single_copy_experiment/analysis.py; seed 9 for the slot resampling of the tile-exclusion variants).
Checkpoint every 100 replicas (out/cache/). Run after code/prepare_workspace.py:
    python code/single_copy_reanalysis/reanalysis.py [B=1000]   ->   code/single_copy_reanalysis/out/results.json,
    out/leave_one_tile_out.csv, out/bootstrap.npz"""
import sys, os, json, pickle, time
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.path.join(HERE, ".."))
sys.path.insert(0, "single_copy_numbers/lib")
import numpy as np, analysis as A, design as P, circuits as O
from common import DANE
OUTD = os.path.join(HERE, "out"); B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
os.makedirs(OUTD + "/cache", exist_ok=True)
JOB = "db0cks6p9f3c73dakfeg"
plan = json.load(open("single_copy_experiment/plan/plan.json")); pj = A.Proj(plan["design"])
K = np.load(f"single_copy_experiment/results/{JOB}.npz")["K"]
EXP = json.load(open(f"single_copy_experiment/results/analysis_{JOB}.json"))
KAL = json.load(open("single_copy_experiment/results/calibration_before_submission.json"))["qubits"]
p = 0.14; w = P.weights(p)
CODE = [a + 4 * b for a in range(3) for b in range(3)]

# ---------------- six-projector witness, P_K
phi = (1 + 5 ** 0.5) / 2
vs = np.array([[0, 1, phi], [0, -1, phi], [1, phi, 0], [-1, phi, 0], [phi, 0, 1], [phi, 0, -1]], float)
vs /= np.linalg.norm(vs, axis=1)[:, None]
sig = [0, 1, 4, 5, 3, 2]                     # sigma = (1,2,5,6,4,3), 1-based
rid = np.load(DANE / "ensemble4.npz")["rho"]
PKref = np.eye(9) - 4 * rid
cands = {"v_k x v_s(k)": [np.kron(vs[k], vs[sig[k]]) for k in range(6)],
         "v_s(k) x v_k": [np.kron(vs[sig[k]], vs[k]) for k in range(6)]}
chk = {}
for nm, ps_ in cands.items():
    Sm = sum(np.outer(v, v) for v in ps_)
    chk[nm] = float(np.abs(5 / 6 * Sm - PKref).max())
best = min(chk, key=chk.get); PSI9 = np.array(cands[best]); assert chk[best] < 1e-10, chk
PK9 = PKref; S9 = PSI9.T @ PSI9
PSI16 = np.zeros((6, 16)); PSI16[:, CODE] = PSI9
PK16 = np.zeros((16, 16)); PK16[np.ix_(CODE, CODE)] = PK9
prod_min = []   # check separable bound: min over product vectors of <ab|P_K|ab> (random search, sanity)
rr = np.random.default_rng(0)
for _ in range(20000):
    a_ = rr.normal(size=3) + 1j * rr.normal(size=3); b_ = rr.normal(size=3) + 1j * rr.normal(size=3)
    v = np.kron(a_ / np.linalg.norm(a_), b_ / np.linalg.norm(b_)); prod_min.append(np.real(v.conj() @ PK9 @ v))
Mcode = pj.M16[np.ix_(CODE, CODE)]
ident = dict(PK_from_six=best, err_56S_vs_PK=chk[best], err_M_vs_7_6I_minus_3_2PK=float(np.abs(Mcode - (7 / 6 * np.eye(9) - 1.5 * PK9)).max()),
             M16_outside_code_norm=float(np.abs(pj.M16 - np.pad(Mcode, 0) * 0 - 0).max()) if False else None,
             random_product_min_PK=float(min(prod_min)), rank_PK=int(round(np.trace(PK9))))
M16c = np.zeros((16, 16)); M16c[np.ix_(CODE, CODE)] = Mcode
ident["M16_outside_code_maxabs"] = float(np.abs(pj.M16 - M16c).max())


def ptA16(r):
    return r.reshape(4, 4, 4, 4).transpose(0, 3, 2, 1).reshape(16, 16)


# ideal Pauli vectors of code states (for 'full exclusion' substitution)
Vens = np.load(DANE / "ensemble4.npz")["V"]
EID = {j: np.real(np.einsum("i,pij,j->p", O.ideal_vector(j, Vens).conj(), P.OPS, O.ideal_vector(j, Vens))) for j in range(13)}

NAMES = ["W", "lam", "omega", "S", "omega_u", "S_u", "lam16", "leak", "W_u_norm"]


def stats_e(e):
    r16 = A.rho_from(e); r9 = A.code9(r16); tr = float(np.real(np.trace(r9)))
    rc = r9 / tr; rn = r16 / np.real(np.trace(r16))
    W = float(np.real(np.trace(pj.M16 @ r16))) / tr
    lam = float(np.linalg.eigvalsh(A.ptA9(rc)).min())
    om = float(np.real(np.trace(PK9 @ rc))); S = float(np.real(np.trace(S9 @ rc)))
    om_u = float(np.real(np.trace(PK16 @ rn))); S_u = float(np.real(np.einsum("ki,ij,kj->", PSI16, rn, PSI16)))
    lam16 = float(np.linalg.eigvalsh(ptA16(rn)).min())
    return np.array([W, lam, om, S, om_u, S_u, lam16, 1 - tr, float(np.real(np.trace(pj.M16 @ rn)))])


def mix(E, sets, subst):
    e = np.zeros(256)
    for j in range(13):
        e += w[j] * (E[sets[j]].mean(0) if len(sets[j]) else EID[j])
    return e


# ---------------- readout ranking (in-job calibration)
e0, e1, Ainv = A.readout_cal(K, pj)
F = A.slot_freqs(K, pj)
I16 = np.repeat(np.eye(16)[None], pj.N, 0)
Emit, _ = A.slot_expect(F, Ainv, pj); Eraw, _ = A.slot_expect(F, I16, pj)
logical = lambda tile: [tile[1], tile[0], tile[2], tile[3]]          # [a0, a1, b0, b1]
ro_mean = ((e0 + e1) / 2).mean(1); ro_max = np.maximum(e0, e1).max(1)
order = list(np.argsort(-ro_mean))
t127 = [t for t, tl in enumerate(plan["tiles"]) if 127 in tl][0]
excl = {"ex_t127": [t127], "ex_worst1": order[:1], "ex_worst2": order[:2], "ex_worst3": order[:3]}
# variants of slot sets: 'm' = only member slots on the excluded tiles dropped (code-state slot kept, as in the jackknife);
# 'f' = all slots dropped, a code state left without slots replaced by its ideal product state
VAR = {"full": [list(s) for s in pj.per_state]}
for nm, T in excl.items():
    VAR[nm + "_m"] = [[i for i in s if pj.slot_tile[i] not in T] if j < 4 else list(s) for j, s in enumerate(pj.per_state)]
    VAR[nm + "_f"] = [[i for i in s if pj.slot_tile[i] not in T] for j, s in enumerate(pj.per_state)]
point = {v: {"mit": stats_e(mix(Emit, s, True)).tolist(), "raw": stats_e(mix(Eraw, s, True)).tolist()} for v, s in VAR.items()}

# ---------------- bootstrap with checkpoint
CK = OUTD + f"/cache/boot_B{B}.pkl"
if os.path.exists(CK):
    st = pickle.load(open(CK, "rb"))
else:
    st = dict(b=0, r7=np.random.default_rng(7).bit_generator.state, r8=np.random.default_rng(8).bit_generator.state,
              r9=np.random.default_rng(9).bit_generator.state, shot=[], two=[], slot=[])
r7, r8, r9 = (np.random.default_rng() for _ in range(3))
r7.bit_generator.state, r8.bit_generator.state, r9.bit_generator.state = st["r7"], st["r8"], st["r9"]


def slot_quant(E):
    out = []
    for sg in range(pj.nslots):
        r16 = A.rho_from(E[sg]); r9_ = A.code9(r16); tr = np.real(np.trace(r9_)); rc = r9_ / tr
        out.append([1 - tr, np.real(np.trace(PK9 @ rc)), np.real(np.trace(pj.M16 @ r16)) / tr, np.linalg.eigvalsh(A.ptA9(rc)).min()])
    return np.array(out)


t0 = time.time()
while st["b"] < B:
    Kb = A.resample(K, r7)
    _, _, Ab = A.readout_cal(Kb, pj); Fb = A.slot_freqs(Kb, pj)
    Em, _ = A.slot_expect(Fb, Ab, pj); Er, _ = A.slot_expect(Fb, I16, pj)
    st["shot"].append(np.array([[stats_e(mix(Em, s, True)), stats_e(mix(Er, s, True))] for s in VAR.values()]))
    st["slot"].append(slot_quant(Em))
    Kb = A.resample(K, r8)
    sets0 = [list(r8.choice(pj.per_state[j], len(pj.per_state[j]), replace=True)) if j < 4 else pj.per_state[j] for j in range(13)]
    _, _, Ab = A.readout_cal(Kb, pj); Fb = A.slot_freqs(Kb, pj)
    Em, _ = A.slot_expect(Fb, Ab, pj); Er, _ = A.slot_expect(Fb, I16, pj)
    rows = []
    for v, s in VAR.items():
        ss = sets0 if v == "full" else [list(r9.choice(s[j], len(s[j]), replace=True)) if (j < 4 and len(s[j])) else s[j] for j in range(13)]
        rows.append([stats_e(mix(Em, ss, True)), stats_e(mix(Er, ss, True))])
    st["two"].append(np.array(rows))
    st["b"] += 1
    if st["b"] % 100 == 0 or st["b"] == B:
        st["r7"], st["r8"], st["r9"] = r7.bit_generator.state, r8.bit_generator.state, r9.bit_generator.state
        pickle.dump(st, open(CK + ".tmp", "wb")); os.replace(CK + ".tmp", CK)
        print(f"{st['b']}/{B} {time.time() - t0:.0f}s", flush=True)

SH = np.array(st["shot"]); TW = np.array(st["two"]); SL = np.array(st["slot"])     # (B, nvar, 2, 9)
np.savez(OUTD + "/bootstrap.npz", shot=SH, two=TW, slot=SL, variants=np.array(list(VAR)), names=np.array(NAMES))
I = {n: i for i, n in enumerate(NAMES)}


def zs(pt, sd):
    return dict(zW=(pt[I["W"]] - 1) / sd[I["W"]], zL=pt[I["lam"]] / sd[I["lam"]], z_omega=(1 / 9 - pt[I["omega"]]) / sd[I["omega"]],
                z_S=(2 / 15 - pt[I["S"]]) / sd[I["S"]], z_omega_u=(1 / 9 - pt[I["omega_u"]]) / sd[I["omega_u"]],
                z_S_u=(2 / 15 - pt[I["S_u"]]) / sd[I["S_u"]], z_lam16=pt[I["lam16"]] / sd[I["lam16"]])


res = {}
for iv, v in enumerate(VAR):
    res[v] = {}
    for im, m in enumerate(("mit", "raw")):
        pt = np.array(point[v][m]); d = {"point": dict(zip(NAMES, pt.tolist()))}
        for bn, arr in (("shot", SH), ("two_stage", TW)):
            sd = arr[:, iv, im].std(0, ddof=1)
            d[bn] = dict(sd=dict(zip(NAMES, sd.tolist())), **{k: float(x) for k, x in zs(pt, sd).items()})
        res[v][m] = d
res["full"]["check_vs_archive"] = dict(
    W=EXP["liniowa"]["W"], lam=EXP["liniowa"]["lam"], sdW_shot=EXP["boot_strzaly"]["sd_W"], sdL_shot=EXP["boot_strzaly"]["sd_lam"],
    sdW_2st=EXP["boot_dwustopniowy"]["sd_W"], sdL_2st=EXP["boot_dwustopniowy"]["sd_lam"],
    dW_shot=abs(res["full"]["mit"]["shot"]["sd"]["W"] - EXP["boot_strzaly"]["sd_W"]),
    dW_2st=abs(res["full"]["mit"]["two_stage"]["sd"]["W"] - EXP["boot_dwustopniowy"]["sd_W"]))

# ---------------- per-tile table
fid = A.slot_fidelity(Emit, pj); fsd = np.array(EXP["spojnosc"]["F_slotow_sd"])
sq = slot_quant(Emit); sq_sd = SL.std(0, ddof=1)
jk = {r["t"]: r for r in EXP["spojnosc"]["scyzoryk"]}
tiles = []
for t, tl in enumerate(plan["tiles"]):
    lq = logical(tl)
    slots = []
    for sg in np.flatnonzero(pj.slot_tile == t):
        j = int(pj.slot_state[sg]); vid = O.ideal_vector(j, Vens)[CODE]
        slots.append(dict(block=int(plan["design"]["slots"][sg]["b"]), state=j, kind="member" if j < 4 else "code",
                          F=float(fid[sg]), F_sd=float(fsd[sg]), leak=float(sq[sg, 0]), leak_sd=float(sq_sd[sg, 0]),
                          omega=float(sq[sg, 1]), omega_sd=float(sq_sd[sg, 1]), omega_ideal=float(np.real(vid.conj() @ PK9 @ vid)),
                          W=float(sq[sg, 2]), W_sd=float(sq_sd[sg, 2]), lam=float(sq[sg, 3]), lam_sd=float(sq_sd[sg, 3])))
    Tm = [[i for i in s if pj.slot_tile[i] != t] if j < 4 else list(s) for j, s in enumerate(pj.per_state)]
    loo = stats_e(mix(Emit, Tm, True))
    tiles.append(dict(tile=t, qubits_physical_a0a1b0b1=lq, e0=e0[t].tolist(), e1=e1[t].tolist(), ro_mean=float(ro_mean[t]),
                      ro_max=float(ro_max[t]), ibm_readout_error=[KAL[str(q)].get("readout_error") for q in lq],
                      ibm_p0_given1=[KAL[str(q)].get("prob_meas0_prep1") for q in lq],
                      without_tile=dict(W=float(loo[0]), lam=float(loo[1]), omega=float(loo[2]), S=float(loo[3]),
                                        W_archived_jackknife=jk[t]["W"], lam_archived_jackknife=jk[t]["lam"]),
                      slots=slots))
out = dict(job=JOB, p=p, B=B, identities=ident, t127=t127, readout_order_by_mean=[int(x) for x in order],
           exclusions={k: [int(x) for x in v] for k, v in excl.items()}, results=res, tiles=tiles,
           note="omega = Tr(P_K rho_c), S = sum_k <psi_k|rho_c|psi_k> (= 6/5 omega), *_u = unprojected (16-dim rho normalised, no code filter);"
                " 'mit' = product readout mitigation, 'raw' = none; variant suffix _m: member slots on excluded tiles dropped, code slot kept;"
                " _f: all slots dropped, orphaned code state replaced by its ideal product state.")
json.dump(out, open(OUTD + "/results.json", "w"), indent=1, default=float)
with open(OUTD + "/leave_one_tile_out.csv", "w") as fh:
    fh.write("tile,qubits_a0_a1_b0_b1,readout_error_mean,readout_error_max,min_slot_fidelity,max_slot_leakage,W_without_tile,lambda_without_tile,omega_without_tile\n")
    for t in tiles:
        wo = t["without_tile"]
        fh.write("%d,%s,%.5f,%.5f,%.4f,%.4f,%.6f,%.6f,%.6f\n" % (t["tile"], " ".join(str(q) for q in t["qubits_physical_a0a1b0b1"]), t["ro_mean"], t["ro_max"],
                 min(x["F"] for x in t["slots"]), max(x["leak"] for x in t["slots"]), wo["W"], wo["lam"], wo["omega"]))
print("DONE", json.dumps(res["full"]["mit"]["shot"], default=float)[:400])
