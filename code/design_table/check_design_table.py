#!/usr/bin/env python
"""Cross-check data/design_table/design_table.csv against the stored plan and the transpiled circuits (QPY),
and the stored bit strings against the stored counts.  Needs qiskit (env `ml`); run after code/prepare_workspace.py.

 1. every CSV row agrees with plan.json["design"] (state, setting, calibration pattern, tile, physical qubits);
 2. sha256(plan_transpiled_circuits.qpy) == plan.json["qpy_sha256"]; 208 circuits with the names of plan.json;
 3. for every (circuit, tile): the instructions on the tile's 4 physical qubits never touch another qubit, logical
    qubit k is measured into classical bit 4t+k, and the exact 4-qubit outcome distribution of the tile equals the
    distribution intended for the (state, setting) or calibration pattern READ FROM THE CSV (max deviation printed);
 4. counts K[c, t, x] recomputed from the bit strings (qiskit BitArray byte order) equal the stored counts exactly.
Exit code 1 on any mismatch.
Usage: python code/design_table/check_design_table.py
"""
import csv, hashlib, io, itertools, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HW = ROOT / "data/hardware_ibm_aachen_db0cks6p9f3c73dakfeg"
sys.path.insert(0, str(ROOT / "code/single_copy_experiment"))
import circuits as O                     # noqa: E402  (encoding conventions of the experiment)
from qiskit import qpy                 # noqa: E402

SETTINGS = ["".join(s) for s in itertools.product("XYZ", repeat=4)]
bad = []
plan = json.load(open(HW / "plan.json")); D = plan["design"]
rows = list(csv.DictReader(open(ROOT / "data/design_table/design_table.csv")))
assert len(rows) == 208 * 23
# 1. CSV vs plan
for r in rows:
    c, t = int(r["circuit_index"]), int(r["tile_index"])
    sl = D["circuits"][c]["tiles"][t]
    a1, a0, b0, b1 = D["tiles"][t]
    ok = r["circuit_name"] == plan["names"][c] and r["physical_path_a1_a0_b0_b1"] == f"{a1}-{a0}-{b0}-{b1}" \
        and r["classical_bits_of_logical_q0_q1_q2_q3"] == "-".join(str(4 * t + k) for k in range(4))
    if sl[0] == "tomo":
        ok &= int(r["state_index"]) == sl[1] and SETTINGS.index(r["measurement_setting_q0q1q2q3"]) == sl[2]
    else:
        ok &= r["calibration_pattern_q0q1q2q3"] == sl[1]
    if not ok:
        bad.append(("csv/plan", c, t))
print(f"1. CSV vs plan.json design: {len(rows)} rows, mismatches {sum(1 for b in bad if b[0] == 'csv/plan')}")
# 2. QPY
raw = (HW / "plan_transpiled_circuits.qpy").read_bytes()
h_ok = hashlib.sha256(raw).hexdigest() == plan["qpy_sha256"]
circs = qpy.load(io.BytesIO(raw))
n_ok = len(circs) == 208 and [q.name for q in circs] == plan["names"]
print(f"2. qpy sha256 == plan.qpy_sha256: {h_ok}; 208 circuits with plan names: {n_ok}")
if not (h_ok and n_ok):
    bad.append(("qpy", h_ok, n_ok))
# 3. exact tile distributions vs CSV labels
V = np.load(ROOT / "code/single_copy_experiment/data/ensemble4.npz")["V"]
maxdev = 0.0
for r in rows:
    c, t = int(r["circuit_index"]), int(r["tile_index"])
    tile = [int(x) for x in r["physical_path_a1_a0_b0_b1"].split("-")]
    try:
        p = O.tile_marginal_exact(circs[c], tile, t)     # asserts the measurement map 4t+k and tile isolation
    except AssertionError as e:
        bad.append(("tile", c, t, str(e))); continue
    if r["circuit_kind"] == "kal":
        q = O.intended_kal(r["calibration_pattern_q0q1q2q3"])
    else:
        q = O.intended_probs(int(r["state_index"]), SETTINGS.index(r["measurement_setting_q0q1q2q3"]), V)
    dev = float(np.abs(p - q).max()); maxdev = max(maxdev, dev)
    if dev > 1e-9:
        bad.append(("dist", c, t, dev))
print(f"3. exact tile distributions vs CSV (state, setting): {len(rows)} tiles, max |p - p_intended| = {maxdev:.2e}")
# 4. bits -> counts
K = np.load(HW / "db0cks6p9f3c73dakfeg_counts.npz")["K"]
B = np.load(HW / "db0cks6p9f3c73dakfeg_bitstrings.npz")
K2 = np.zeros_like(K)
for c in range(208):
    a = B[f"c{c:03d}"]                                    # (shots, 12) uint8, big-endian bytes
    bits = np.unpackbits(a[:, ::-1], axis=1, bitorder="little")   # column i = classical bit i
    for t in range(23):
        x = sum(bits[:, 4 * t + k].astype(int) << k for k in range(4))
        K2[c, t] = np.bincount(x, minlength=16)
k_ok = np.array_equal(K, K2)
print(f"4. counts recomputed from bit strings == stored counts: {k_ok} (total shots {int(K.sum() // 23)})")
if not k_ok:
    bad.append(("counts",))
print("RESULT:", "OK" if not bad else f"FAIL ({len(bad)}) {bad[:5]}")
sys.exit(1 if bad else 0)
