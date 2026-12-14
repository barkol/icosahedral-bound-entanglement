#!/usr/bin/env python
"""Write the design table of job db0cks6p9f3c73dakfeg (ibm_aachen): one row per (circuit, tile).

Source: plan.json["design"] (the planned design; the canonical plan hash covers it) and the encoding
conventions of single_copy_experiment/circuits.py and design.py:
  * tile t = physical path (a1, a0, b0, b1); logical qubits 0..3 -> physical [a0, a1, b0, b1];
    qutrit A = logical (0, 1), qutrit B = logical (2, 3), level a = bit0 + 2*bit1;
  * logical qubit k of tile t is measured into classical bit 4t + k;
  * tile outcome index x = sum_k bit(4t+k) * 2^k (as in the counts array K[c, t, x]);
  * states 0..3 = ensemble members (ensemble4.npz), 4..12 = code states |a, b> with j = state - 4 = 3a + b;
  * measurement setting s = itertools.product("XYZ", repeat=4)[s], letter k for logical qubit k;
  * calibration circuits ('kal'): pattern character k = 1 means logical qubit k prepared in |1>.
Bit strings (data/.../db0cks6p9f3c73dakfeg_bitstrings.npz, key c000..c207, array (3100, 12) uint8) follow the
qiskit BitArray convention: byte order big-endian, i.e. classical bit i is bit (i % 8) of byte [11 - i // 8].
Usage: python code/design_table/make_design_table.py   (writes data/design_table/design_table.csv)
"""
import csv, itertools, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "data/hardware_ibm_aachen_db0cks6p9f3c73dakfeg/plan.json"
OUT = ROOT / "data/design_table/design_table.csv"
SETTINGS = ["".join(s) for s in itertools.product("XYZ", repeat=4)]


def state_label(s):
    if s < 4:
        return f"ensemble_member_{s}"
    j = s - 4
    return f"code_state_|{j // 3},{j % 3}>"


def main():
    plan = json.load(open(PLAN))
    D = plan["design"]
    tiles, names = D["tiles"], plan["names"]
    assert len(D["circuits"]) == len(names) == plan["n_circuits"] == 208 and D["N"] == len(tiles) == 23
    rows = []
    for c, circ in enumerate(D["circuits"]):
        for t, sl in enumerate(circ["tiles"]):
            a1, a0, b0, b1 = tiles[t]
            row = dict(circuit_index=c, circuit_name=names[c], circuit_kind=circ["kind"],
                       block=circ.get("b", ""), round=circ.get("r", circ.get("k", "")), tile_index=t,
                       physical_path_a1_a0_b0_b1=f"{a1}-{a0}-{b0}-{b1}",
                       physical_qubits_of_logical_q0_q1_q2_q3=f"{a0}-{a1}-{b0}-{b1}",
                       classical_bits_of_logical_q0_q1_q2_q3="-".join(str(4 * t + k) for k in range(4)),
                       shots=plan["shots"])
            if sl[0] == "tomo":
                _, st, s = sl
                row.update(state_index=st, state_label=state_label(st), setting_index=s,
                           measurement_setting_q0q1q2q3=SETTINGS[s], calibration_pattern_q0q1q2q3="")
            elif sl[0] == "kal":
                row.update(state_index="", state_label="readout_calibration", setting_index="",
                           measurement_setting_q0q1q2q3="ZZZZ", calibration_pattern_q0q1q2q3=sl[1])
            else:
                raise SystemExit(f"unknown slot {sl}")
            rows.append(row)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(rows)} rows (208 circuits x 23 tiles), plan_hash {plan['plan_hash'][:16]}")


if __name__ == "__main__":
    main()
