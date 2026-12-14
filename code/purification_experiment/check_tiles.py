"""Calibration of the tiles of the purification experiment against the selection thresholds quoted in the Methods
(readout error 3%, T1 80 microseconds, T2 50 microseconds, CZ error 1%), and their disjointness and separation.
Reads data/hardware_ibm_kingston_purification/{design.json, calibration_snapshot_ibm_kingston.json}.  Standard library only.
    python code/purification_experiment/check_tiles.py   ->   data/hardware_ibm_kingston_purification/tiles_check.json"""
import json, os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "hardware_ibm_kingston_purification")
des = json.load(open(os.path.join(D, "design.json"))); cal = json.load(open(os.path.join(D, "calibration_snapshot_ibm_kingston.json")))
Q = cal["qubits"]; G = cal["two_qubit_errors"]; tiles = des["tiles_physical_qubits"]; rows = []
nb = {}
for k in G:
    a, b = map(int, k.split(",")); nb.setdefault(a, set()).add(b)
for t, q in enumerate(tiles):
    cz = [G[f"{a},{b}"]["err"] for a, b in zip(q[:-1], q[1:])]
    rows.append({"tile": t, "qubits": q, "max_readout_error": max(Q[str(x)]["ro_err"] for x in q), "min_T1_us": 1e6 * min(Q[str(x)]["T1"] for x in q),
                 "min_T2_us": 1e6 * min(Q[str(x)]["T2"] for x in q), "max_cz_error": max(cz),
                 "analysed": t not in des.get("tiles_excluded_from_analysis", [])})
    rows[-1]["within_thresholds"] = bool(rows[-1]["max_readout_error"] <= 0.03 and rows[-1]["min_T1_us"] >= 80 and rows[-1]["min_T2_us"] >= 50 and rows[-1]["max_cz_error"] <= 0.01)
used = [x for q in tiles for x in q]; owner = {x: t for t, q in enumerate(tiles) for x in q}
out = {"calibration_last_update": cal["last_update"], "tiles": rows, "all_within_thresholds": all(r["within_thresholds"] for r in rows),
       "tiles_disjoint": len(used) == len(set(used)),
       "no_coupler_between_different_tiles": all(owner.get(y, owner[x]) == owner[x] for x in used for y in nb.get(x, ()))}
json.dump(out, open(os.path.join(D, "tiles_check.json"), "w"), indent=1)
for r in rows: print(r)
print({k: v for k, v in out.items() if k != "tiles"})
