"""Analysis of the experiment with the twirl applied on the processor (ibm_kingston, 13 December 2026).

Reads   data/hardware_ibm_kingston_twirl/{design.json, stageA_*_counts.npz, stageB_*_counts.npz}
Writes  data/hardware_ibm_kingston_twirl/analysis.json   (all numbers quoted in the paper)
        figures/fig3_purified_state/data/fig3_twirl.npz (figure cache)

Every circuit prepares the icosahedral state (14 CZ) and then applies D(g) (x) D'(g) with gates, g one of the 60 rotations
of the icosahedron. Counts of all circuits that measure the same setting on the same tile are summed over the group
elements; with six tiles every element occurs exactly twice in each setting, so the average over the tiles is the exact
twirl of the prepared states. No twirl is applied in the analysis.
Estimator, readout mitigation, projection onto the code subspace and the two-stage bootstrap are those of
code/purification_experiment/analyze.py (imported; it has no side effects on import).
Usage: python analyze_twirl.py [B=2000]   (B = 2000 replicas and seed 20261210, the defaults of the analysis fixed before the run)
"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(HERE, "..", "purification_experiment"))
import analyze as P

DATA = os.path.join(ROOT, "data", "hardware_ibm_kingston_twirl"); FIGDATA = os.path.join(ROOT, "figures", "fig3_purified_state", "data")


def aggregate(des, jobs, n_set):
    """Sum of the counts over the group elements: K[row + calibration, tile, 16] and circuit records for analyze.py."""
    T = len(des["tiles_physical_qubits"]); K = np.zeros((n_set + 4, T, 16), int)
    for z in jobs:
        J = des["jobs"][z]; Kz = np.load(os.path.join(DATA, J["counts_file"]))["K"]; cal = 0
        for c, o in enumerate(J["circuits"]):
            if o["kind"] == "measurement":
                assert o["setting_index"] == [(o["row"] + t) % n_set for t in range(T)]; K[o["row"]] += Kz[c]
            else:
                assert o["pattern_index"] == [(cal + t) % 4 for t in range(T)]; K[n_set + cal] += Kz[c]; cal += 1
    circ = [{"kind": "measurement", "delay_index": 0, "setting_index": [(s + t) % n_set for t in range(T)]} for s in range(n_set)]
    circ += [{"kind": "calibration", "pattern_index": [(k + t) % 4 for t in range(T)]} for k in range(4)]
    return K, circ


def group_balance(des, jobs, n_set):
    """Number of occurrences of every group element in every setting, summed over the tiles."""
    T = len(des["tiles_physical_qubits"]); M = np.zeros((n_set, 60), int)
    for z in jobs:
        for o in des["jobs"][z]["circuits"]:
            if o["kind"] == "measurement":
                for t in range(T): M[o["setting_index"][t], o["group_element_index"][t]] += 1
    return M


if __name__ == "__main__":
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    des = json.load(open(os.path.join(DATA, "design.json"))); pat = des["calibration_patterns"]; out = {}
    D = [np.kron(np.array(g["D"]), np.array(g["D_prime"])) for g in des["group_elements"]]
    out["group_check"] = {"max_deviation_PK_invariance": float(max(np.abs(u @ P.PK @ u.T - P.PK).max() for u in D)),
                          "n_cz_per_element": sorted(set(g["n_cz"] for g in des["group_elements"]))}
    # ---- stage A (pilot): omega from seven settings
    SA = [tuple(u) for u in des["settings_stageA"]]; KA, cA = aggregate(des, ["A"], len(SA))
    A7 = (P.functional(P.PK16, SA), P.functional(P.PI_CODE, SA)); omA = float(P.omega_only(KA, cA, SA, pat, A7)[0])
    rng = np.random.default_rng(P.SEED); bA = np.array([P.omega_only(*P.resample(KA, cA, rng, True), SA, pat, A7)[0] for _ in range(B)])
    out["stageA"] = {"job_id": des["jobs"]["A"]["job_id"], "omega": omA, "omega_sd_two_stage": float(bA.std(ddof=1)), "go_to_stageB": omA <= 0.08}
    # ---- stage B: tomography, 81 settings, five jobs
    zB = [z for z in des["jobs"] if z.startswith("B")]; SB = [tuple(u) for u in des["settings_stageB"]]
    M = group_balance(des, zB, len(SB)); out["stageB_group_occurrences_per_setting"] = sorted(set(M.ravel().tolist()))
    KB, cB = aggregate(des, zB, len(SB)); C = P.tomography(SB); T = KB.shape[1]
    g = P.mitigated_frequencies(KB, cB, len(SB), pat)[0]
    pt, rc = P.state_stats(g.mean(0), C); tiles = [P.state_stats(g[t], C)[0] for t in range(T)]
    a = float(np.real(np.trace(P.P4 @ rc))); flat = a * P.P4 / 4 + (1 - a) * P.PK / 5
    pt.update({"weight_on_range_of_rho_ico": a, "trace_distance_from_family": float(0.5 * np.abs(np.linalg.eigvalsh(rc - flat)).sum()),
               "lambda_on_family": float(pt["omega"] / 5)})
    out["stageB"] = {"job_ids": [des["jobs"][z]["job_id"] for z in zB], "point": pt, "tiles": tiles}; boot = {}
    for name, two in (("two_stage", True), ("shots", False)):
        rng = np.random.default_rng(P.SEED); reps = []; reps_t = []
        for _ in range(B):
            Kb, cb = P.resample(KB, cB, rng, two); gb = P.mitigated_frequencies(Kb, cb, len(SB), pat)[0]; reps.append(P.state_stats(gb.mean(0), C)[0])
            if not two: reps_t.append([[P.state_stats(gb[t], C)[0][q] for q in ("omega", "lambda")] for t in range(T)])
        boot[name] = {q: np.array([r[q] for r in reps]) for q in ("omega", "lambda")}
        sd = {q: float(v.std(ddof=1)) for q, v in boot[name].items()}
        out["stageB"][name] = {"B": B, "sd": sd, "z_entanglement": (1 / 9 - pt["omega"]) / sd["omega"], "z_PPT": pt["lambda"] / sd["lambda"],
                               "fraction_replicas_lambda_le_0": float(np.mean(boot[name]["lambda"] <= 0))}
        if not two: tile_sd = np.array(reps_t).std(0, ddof=1)
    s = out["stageB"]
    out["decision"] = {"bound_entanglement_5_sigma": bool(s["two_stage"]["z_entanglement"] >= 5 and s["two_stage"]["z_PPT"] >= 5)}
    json.dump(out, open(os.path.join(DATA, "analysis.json"), "w"), indent=1)
    os.makedirs(FIGDATA, exist_ok=True)
    np.savez(os.path.join(FIGDATA, "fig3_twirl.npz"), omega=pt["omega"], lam=pt["lambda"], om_t=np.array([x["omega"] for x in tiles]),
             lam_t=np.array([x["lambda"] for x in tiles]), tile_sd=tile_sd, b_om=boot["two_stage"]["omega"], b_lam=boot["two_stage"]["lambda"])
    print(json.dumps({k: v for k, v in out.items() if k != "stageB"}, indent=1))
    print(json.dumps({k: v for k, v in s.items() if k != "tiles"}, indent=1))
    print("tiles omega", np.round([x["omega"] for x in tiles], 4).tolist(), "lambda", np.round([x["lambda"] for x in tiles], 4).tolist())
