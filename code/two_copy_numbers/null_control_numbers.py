"""Numbers and figure data of the null control (job db1477aboios73dt34b0, ibm_aachen).

Reads (never writes) the workspace of code/null_control (results/, sim/, plan/, data/, state.json),
the analysis output of the two-copy job (code/two_copy_experiment/results/), two_copy_numbers.json (bias of the
rho_ico protocol in the device models), and data/two_copy_gap/ (provenance: timeline, design-log values).
Writes null_control_numbers.json and data/fig_F_zero.npz. Compute-if-missing (--force recomputes).
Stops at the first inconsistency (assert)."""
import hashlib, json, os, sys
import numpy as np

TU = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(TU, "..", ".."))
P0D = os.path.join(ROOT, "code", "null_control")
DD = os.path.join(ROOT, "data", "two_copy_gap", "null_control_db1477aboios73dt34b0")
PROV = os.path.join(ROOT, "data", "two_copy_gap", "provenance")
JOB = "db1477aboios73dt34b0"
OUT_J, OUT_N = os.path.join(TU, "null_control_numbers.json"), os.path.join(TU, "data", "fig_F_zero.npz")
if os.path.exists(OUT_J) and os.path.exists(OUT_N) and "--force" not in sys.argv:
    print("exists:", OUT_J, OUT_N); sys.exit(0)
os.makedirs(os.path.dirname(OUT_N), exist_ok=True)
J = lambda p: json.load(open(os.path.join(P0D, p)))
A = J(f"results/analysis_data_{JOB}.json"); M = J(f"results/{JOB}.json"); S = J("state.json"); PL = J("plan/plan.json")
PR = J("plan/plan_record.json"); KAT = J("data/angles.json"); POR = J("plan/comparison_ico.json")
E, D = A["estymaty"]["P0"], A["decyzja"]
F0, sd, sd2, sdj = E["F"], A["sd_boot"]["P0"], A["sd_dwustopniowe"]["P0"], A["sd_jackknife_kafelki9"]["P0"]
# planned rule, reproduced independently
assert abs(D["z0"] - F0 / sd) < 1e-12 and D["N1"] == (abs(F0) <= 2 * sd) is True
assert abs(D["U95"] - (F0 + 1.645 * sd)) < 1e-12 and D["N2"] == (D["U95"] <= 1 / 12) is True and D["PASS"] is True
De = D["Delta"]
Fi = json.load(open(os.path.join(ROOT, "code", "two_copy_experiment", "results", "analysis_data_db12j6p4b8bs73aaofa0.json")))
sdi, sdi2 = Fi["sd_boot"]["P0"], Fi["sd_dwustopniowe"]["P0"]
assert abs(De["F_ico"] - Fi["estymaty"]["P0"]["F"]) < 1e-15 and abs(De["Delta"] - (De["F_ico"] - F0)) < 1e-15
assert abs(De["sd"] - np.hypot(sdi, sd)) < 1e-12 and abs(De["z"] - De["Delta"] / De["sd"]) < 1e-12
assert abs(De["sd_dwustopniowe"] - np.hypot(sdi2, sd2)) < 1e-12 and abs(De["z_dwustopniowe"] - De["Delta"] / De["sd_dwustopniowe"]) < 1e-12
assert abs(1 - E["m1"] ** 2 / E["m2"] - F0) < 1e-12
# consistency of hashes and of the job record
assert PR["plan_hash"] == PL["plan_hash"] == M["plan_hash"] == S["plan_hash"] == A.get("plan_hash", PR["plan_hash"])
job = S["jobs"][0]; assert job["job_id"] == JOB == M["job_id"] and job["shots"] == PL["shots"] == 1150 and job["n_pub"] == PL["n_circuits"] == 76
assert f"protF0-{PR['plan_hash'][:10]}" in job["tags"] and f"commit-{job['git_commit'][:12]}" in job["tags"]
# commit times (git checks were made on the authors' repository, see timeline.json)
TL = json.load(open(os.path.join(PROV, "timeline.json")))["null_control"]
assert TL["job"] == JOB and TL["job_commit"]["hash"] == job["git_commit"] and all(TL["checks"].values())
hms = lambda s: s[11:19]
tc = lambda c: [TL[c]["hash"][:7], hms(TL[c]["time_utc"])]
ts = M["metrics"]["timestamps"]
CZ = dict(calibration_provider=PL["target_meta"]["last_update_date"], snapshot=hms(PL["target_meta"]["taken_utc"]), plan=hms(PL["built_utc"]),
          code=tc("code_commit"), hash_commit=tc("hash_commit"), job_commit=tc("job_commit"),
          created=hms(ts["created"]), running=hms(ts["running"]), finished=hms(ts["finished"]), results=tc("results_commit"))
assert CZ["calibration_provider"] == "2026-10-04 12:26:16+02:00"
order = [CZ["snapshot"], CZ["plan"], CZ["hash_commit"][1], CZ["job_commit"][1], CZ["created"], CZ["finished"], CZ["results"][1]]
assert order == sorted(order) and CZ["code"][1] < CZ["plan"], (order, CZ)
# simulations before submission (40 realizations, B = 400) for the null state. They were computed for an earlier plan
# of the plan (same circuits (qpy_sha256), same parameters and input files; only the plan text differed)
H_SYM = J("sim/mc_aer.json")["plan_hash"]; SP = TL["simulation_plan_commit"]
assert SP["plan_hash"] == H_SYM != PR["plan_hash"] and SP["qpy_sha256"] == PL["qpy_sha256"] and SP["shots"] == PL["shots"]
assert [k for k in PR["hashed_inputs"] if SP["hashed_inputs"].get(k) != PR["hashed_inputs"][k]] == ["readme_plan_text_sha256"]
SC = ("aer", "aer2x", "koher", "delta1", "delta2", "deltam1", "deltam2"); mc = {}
for s in SC:
    d = J(f"sim/mc_{s}.json"); assert d["plan_hash"] == H_SYM, s
    p = d["podsumowanie"]["P0"]; assert p["n"] == len(d["reps"]) == 40
    mc[s] = {k: p[k] for k in ("F_asympt", "F_srednia", "sd_boot_srednie", "sd_emp", "P_N1", "P_N2", "P_PASS")}
# model bias for rho_ico (full pipeline, device model) and the angle screen
Li = json.load(open(os.path.join(TU, "two_copy_numbers.json")))
bias_ico = {s: Li["mc"][s]["F_asympt"] - 1 / 9 for s in ("aer", "aer2x", "koher")}
DL = json.load(open(os.path.join(PROV, "design_log_values.json")))["null_control"]
sc = DL["angle_screen_F0_aer_8x8"]; mn, me, mx = sc["min"], sc["median"], sc["max"]
import re
r1 = [float(x) for x in re.search(r"asymptotic F0 = \+([0-9.]+) \(aer\), \+([0-9.]+) \(aer2x\), \+([0-9.]+) \(koher\)", KAT["regula"]).groups()]
wyb = KAT["wybor"]
if isinstance(wyb, str):
    import ast
    wyb = ast.literal_eval(wyb)
assert abs(wyb["tA"] - 3 * np.pi / 8) < 1e-6 and abs(wyb["tB"] - np.pi / 2) < 1e-6 and KAT["siatka"] == 8
SO = J("data/probes.json")
pi0, Fnum = DL["probe_overlaps_p_i"], DL["F_numeric_200_starts"]; assert abs(Fnum) < 1e-12
assert POR["identyczne_ref_i_kal"] == POR["sloty_ref_i_kal"] == 508 and POR["rdzen_identyczny_z_ico"] and POR["roznica_CZ_czlonow_zero_minus_ico"]["max"] == 0
assert PL["porownanie_ico"]["tiles_identyczne"] is True
sym1 = {s: (lambda d: dict(F=d["estymaty"]["P0"]["F"], sd=d["sd_boot"]["P0"], verdict=d["decyzja"]["PASS"]))(J(f"sim/analysis_sim_{s}_0.json"))
        for s in ("aer", "aer2x", "koher", "delta2", "deltam2")}
L = dict(job=JOB, qpu_s=M["usage_seconds"], n_circ=PL["n_circuits"], shots=PL["shots"], plan_hash=PR["plan_hash"],
         commit=job["git_commit"], tags=job["tags"], times_utc=CZ,
         budget=dict(remaining=job["remaining_before_s"], estimate=job["est_kons_s"]),
         F0=F0, sd=sd, sd2=sd2, sdj=sdj, z0=D["z0"], U95=D["U95"], N1=D["N1"], N2=D["N2"], PASS=D["PASS"], z0_delta=D["z0_delta"],
         q=A["bootstrap_kwantyle"]["P0"], B=A["B"], Delta=De, sd_ico=sdi, sd2_ico=sdi2,
         m1=E["m1"], m2=E["m2"], m1_2copies=E["m1_z_2kopii"], f1=E["f1"], b1=E["b1"], f2=E["f2"], g2=E["g2"], diag=E["diag_mean"],
         offdiag=E["offdiag_mean"], F3=E["model3"]["F"], b3=E["model3"]["b2"], Fn=E["warianty"]["n"]["F"], Ff=E["warianty"]["f"]["F"],
         g2n=E["warianty"]["n"]["g2"], g2f=E["warianty"]["f"]["g2"],
         loo2=E["loo_ref2"], loo2_max=max(abs(x) for x in E["loo_ref2"].values()), loo1=E["loo_ref1"],
         mc=mc, bias_ico=bias_ico, angle_screen=[mn, me, mx], rule1=r1, angles=[wyb["tA"], wyb["tB"]], p_i0=pi0, F_num=Fnum,
         schmidt=SO.get("members_schmidt"), sym1=sym1, comparison=POR, sim_plan=[H_SYM, SP["hash"][:7], hms(SP["time_utc"])])
json.dump(L, open(OUT_J, "w"), indent=1, default=str)
np.savez(OUT_N, F0=F0, sd=sd, sd2=sd2, sdj=sdj, F3=E["model3"]["F"], Fn=E["warianty"]["n"]["F"], Ff=E["warianty"]["f"]["F"],
         mc_F=mc["aer"]["F_srednia"], mc_sd=mc["aer"]["sd_emp"])
print(json.dumps({k: L[k] for k in ("F0", "sd", "sd2", "sdj", "z0", "U95", "times_utc")}, default=str))
