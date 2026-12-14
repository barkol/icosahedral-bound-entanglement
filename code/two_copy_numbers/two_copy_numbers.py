"""Numbers and figure data of the two-copy measurement of the product-vector gap on ibm_aachen (job db12j6p4b8bs73aaofa0).

Reads (never writes) the workspace of code/two_copy_experiment (results/, sim/, plan/, state.json, data/tiles*.json,
data/probes.json), code/gap_witness/data/prediction_on_data.json and data/two_copy_gap/provenance/.
Writes two_copy_numbers.json (every number of the article and of docs/additional_results.pdf that comes from this job)
and data/fig_F_aachen.npz (data of figure 6). Compute-if-missing: existing outputs are kept unless --force is given.
Stops at the first inconsistency (assert)."""
import json, os, sys
import numpy as np

TU = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(TU, "..", ".."))
PF = os.path.join(ROOT, "code", "two_copy_experiment")
PROV = os.path.join(ROOT, "data", "two_copy_gap", "provenance")
JOB = "db12j6p4b8bs73aaofa0"
OUT_J, OUT_N = os.path.join(TU, "two_copy_numbers.json"), os.path.join(TU, "data", "fig_F_aachen.npz")
if os.path.exists(OUT_J) and os.path.exists(OUT_N) and "--force" not in sys.argv:
    print("exists:", OUT_J, OUT_N); sys.exit(0)
os.makedirs(os.path.dirname(OUT_N), exist_ok=True)
J = lambda p: json.load(open(os.path.join(PF, p)))
A = J(f"results/analysis_data_{JOB}.json"); M = J(f"results/{JOB}.json"); S = J("state.json"); PL = J("plan/plan.json")
PR = J("plan/plan_record.json"); K = J("data/tiles.json"); K0 = J("data/tiles.before_refresh_1214.json")
E = A["estymaty"]["P0"]; D = A["decyzja"]
F, sd, sd2, sdj = E["F"], A["sd_boot"]["P0"], A["sd_dwustopniowe"]["P0"], A["sd_jackknife_kafelki9"]["P0"]
# consistency with the planned decision rule (analysis.decide)
assert abs(D["S1_z"] - F / sd) < 1e-12 and D["S1"] is True
for k, dl in (("1%", 0.01), ("2%", 0.02)):
    assert abs(D["S1_z_delta"][k] - F / np.sqrt(sd**2 + ((1 - F) * dl) ** 2)) < 1e-12
tol = 3 * np.sqrt(sd**2 + ((1 - 1 / 9) * 0.02) ** 2); assert abs(tol - D["S2"]["tolerancja"]) < 1e-12 and D["S2"]["zgodne"]
assert PR["plan_hash"] == PL["plan_hash"] == M["plan_hash"] == S["plan_hash"]
job = S["jobs"][0]; assert job["job_id"] == JOB and job["shots"] == PL["shots"] and job["n_pub"] == PL["n_circuits"]
# provenance: commit times from the timeline (git checks were made on the authors' repository, see timeline.json)
TL = json.load(open(os.path.join(PROV, "timeline.json")))["two_copy_experiment"]
assert TL["job"] == JOB and TL["plan_commit"]["hash"] == job["git_commit"] and all(TL["checks"].values())
assert f"protF-{PR['plan_hash'][:10]}" in job["tags"] and f"commit-{job['git_commit'][:12]}" in job["tags"]
hms = lambda t: t[11:19]
TIMES = dict(rule=[TL["rule_commit"]["hash"][:7], hms(TL["rule_commit"]["time_utc"])],
             plan=[job["git_commit"][:7], hms(TL["plan_commit"]["time_utc"])],
             results=[TL["results_commit"]["hash"][:7], hms(TL["results_commit"]["time_utc"])])
# simulations (Monte Carlo, 40 realizations; plan before the refresh of the tiles)
mc = {}
for s in ("aer", "aer2x", "koher", "delta1", "delta2"):
    d = J(f"sim/mc_{s}.json"); r = d["reps"]
    Fr = np.array([x["P0"]["F"] for x in r]); sr = np.array([x["P0"]["sd"] for x in r]); z = Fr / sr
    z2 = Fr / np.sqrt(sr**2 + ((1 - Fr) * 0.02) ** 2)
    mc[s] = dict(n=len(r), plan=d["plan_hash"][:10], F_mean=float(Fr.mean()), F_asympt=d["podsumowanie"]["P0"]["F_asympt"],
                 sd_emp=float(Fr.std(ddof=1)), sd_boot=float(sr.mean()), z_med=float(np.median(z)),
                 P5=float((z >= 5).mean()), P5_2=float((z2 >= 5).mean()))
assert all(m["plan"] != PR["plan_hash"][:10] for m in mc.values())   # MC computed for the plan before the tile refresh
# single synthetic realizations for the refreshed tiles (aer, aer2x, koher)
sym1 = {}
for s in ("aer", "aer2x", "koher"):
    d = J(f"sim/analysis_sim_{s}_0.json")
    sym1[s] = dict(F=d["estymaty"]["P0"]["F"], sd=d["sd_boot"]["P0"], z=d["decyzja"]["S1_z"])
ref = E["y_ref2"]; v_of = {"chi1,chi1": 5 / 6, "chi2,chi2": 1 / 6}
keys = sorted(ref); v = np.array([v_of.get(",".join(k.split("|")[2:4]), 0.0) for k in keys])
y = np.array([ref[k][0] for k in keys]); r = np.array([ref[k][1] for k in keys]); war = np.array([k[-1] for k in keys])
(f2, g2), *_ = np.linalg.lstsq(np.column_stack([v, r]), y, rcond=None)
assert abs(f2 - E["f2"]) < 1e-12 and abs(g2 - E["g2"]) < 1e-12, "calibration is not reproduced from y_ref2"
m2 = (E["y_ens2"] - g2 * E["r_ens"]) / f2; assert abs(m2 - E["m2"]) < 1e-12
assert abs(1 - E["m1"] ** 2 / E["m2"] - F) < 1e-12
L = dict(job=JOB, qpu_s=M["usage_seconds"], n_circ=PL["n_circuits"], shots=PL["shots"], n9=PL["n9"], n4=PL["n4"],
         active_qubits=PL["aktywne_kubity"], xy4_blocks=PL["dd"]["bloki_XY4"], dd_idle_covered=PL["dd"]["bezczynnosc_pokryta"],
         cz_max=PL["cz_na_obwod"]["max"], t_us=[PL["czas_obwodu_us"]["min"], PL["czas_obwodu_us"]["max"]],
         cz2=sorted({c[0] for c in PL["cz_szablony_2k"].values()}), cz2_prep=sorted({c[1] for c in PL["cz_szablony_2k"].values()}),
         cz1=sorted({c[0] for c in PL["cz_szablony_1k"].values()}),
         plan_hash=PR["plan_hash"], tag=[t for t in job["tags"] if t.startswith("protF")][0],
         commit=job["git_commit"], times_utc=TIMES,
         created=M["metrics"]["timestamps"]["created"], running=M["metrics"]["timestamps"]["running"],
         finished=M["metrics"]["timestamps"]["finished"], built=PL["built_utc"],
         target_taken=PL["target_meta"]["taken_utc"], calibration_provider=PL["target_meta"]["last_update_date"],
         tiles_before_refresh=dict(n9=K0["n9"], n4=K0["n4"], active=K0["aktywne"]), tiles=dict(n9=K["n9"], n4=K["n4"], active=K["aktywne"]),
         tiles_common9=sum(1 for t in K["kafelki9"] if t in K0["kafelki9"]),
         F=F, sd=sd, sd2=sd2, sdj=sdj, z=D["S1_z"], z1=D["S1_z_delta"]["1%"], z2=D["S1_z_delta"]["2%"], z_2st=F / sd2,
         z_jk=F / sdj, q=A["bootstrap_kwantyle"]["P0"], B=A["B"], S2_tol=tol, S2_difference=F - 1 / 9,
         m1=E["m1"], m2=E["m2"], m1_2copies=E["m1_z_2kopii"], f1=E["f1"], b1=E["b1"], f2=E["f2"], g2=E["g2"], r_ens=E["r_ens"],
         diag=E["diag_mean"], offdiag=E["offdiag_mean"], F3=E["model3"]["F"], b3=E["model3"]["b2"],
         Fn=E["warianty"]["n"]["F"], Ff=E["warianty"]["f"]["F"], g2n=E["warianty"]["n"]["g2"], g2f=E["warianty"]["f"]["g2"],
         loo2_max=max(abs(x) for x in E["loo_ref2"].values()), loo1=E["loo_ref1"], mc=mc, sym1=sym1)
# prediction from the tomography of the same state (job db0cks6p9f3c73dakfeg, reconstruction at p = 0, B = 300)
O = json.load(open(os.path.join(ROOT, "code", "gap_witness", "data", "prediction_on_data.json")))
DL = json.load(open(os.path.join(PROV, "design_log_values.json")))["two_copy_experiment"]
ss = J("plan/sim_status.json"); assert ss["plan_hash"] == PR["plan_hash"]
L.update(isa_dp=DL["isa_single_tile_vs_logical_max_abs_dp"], tile_dp=max(ss["done"].values()), n_done=len(ss["done"]),
         budget_conservative_s=PL["budzet"]["szac_kons_s"], connected_9_subsets=DL["connected_9_qubit_subsets_after_filters"],
         final_tile_selection=DL["final_tile_selection"])
SO = J("data/probes.json"); sq = sorted({(round(a * a, 3), round(b * b, 3)) for a, b in SO["members_schmidt"]})
assert len(sq) == 2 and abs(sq[1][0] - 5 / 6) < 1e-3, sq
L.update(schmidt_other=[min(a * a for a, b in SO["members_schmidt"]), max(b * b for a, b in SO["members_schmidt"])])
L.update(tomo_V1=O["dane"]["V1"], tomo_sd=O["sd_boot"]["V1"], tomo_B=O["B"])
assert "(0.003-0.04)" in PR["params"]["regula"]["NIE"]; L["sep_min"] = [0.003, 0.04]
json.dump(L, open(OUT_J, "w"), indent=1)
np.savez(OUT_N, v=v, y=y, r=r, war=war, f2=f2, g2=g2, m2=m2, y_ens=E["y_ens2"], r_ens=E["r_ens"],
         F=F, sd=sd, sd2=sd2, sdj=sdj, F3=E["model3"]["F"], Fn=E["warianty"]["n"]["F"], Ff=E["warianty"]["f"]["F"],
         mc_names=np.array(["aer", "aer2x", "koher"]), mc_F=np.array([mc[s]["F_mean"] for s in ("aer", "aer2x", "koher")]),
         mc_sd=np.array([mc[s]["sd_emp"] for s in ("aer", "aer2x", "koher")]))
print(json.dumps({k: L[k] for k in ("F", "sd", "sd2", "sdj", "z", "z1", "z2", "z_2st", "z_jk", "times_utc")}))
