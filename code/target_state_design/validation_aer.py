"""Validation of Aer noise model (target Kingston) on the ISA circuits of the companion paper: f_Aer vs measured f_k (K0 without DD, K1 with DD).
Result -> data/validation_aer.json (count-if-missing; --force)."""
import io, json, sys, time
from pathlib import Path
import numpy as np
from qiskit import qpy
sys.path.insert(0, str(Path(__file__).resolve().parent))
from target_backend import load_target, run_noisy, W

OUT = W / "data" / "validation_aer.json"
PLAN = W.parent / "aachen_20261002" / "ibm_kingston"
# measured f_k (RESULTS_DD.md, LOO calibration in family); n2q from plan
F_MEAS = {"23_D2": (0.917, 0.931), "23_I3": (0.635, 0.687), "23_mu3": (0.549, 0.741), "23_I4": (0.383, 0.533),
          "23_mu4": (0.416, 0.478), "23_mu5": (0.189, 0.270), "23_mu6": (0.036, 0.302),
          "22_D2": (0.931, 0.933), "22_I3": (0.774, 0.768), "22_mu3": (0.790, 0.770), "22_I4": (0.631, 0.626),
          "22_mu4": (0.699, 0.679)}
STATE = "psi_th045"
SHOTS = 20000


def zval(counts, entry):
    mm = entry["meas_map"]
    n = sum(counts.values())
    if entry["kind"] == "anc":
        p0 = sum(v for k, v in counts.items() if k[::-1][0] == "0") / n
        return 2 * p0 - 1
    par = 0.0
    for k, v in counts.items():   # D2 destructive: parity prod (-1)^{a_i b_i} over pairs; here following przelicz_N
        bits = k[::-1]
        m = len(mm) // 2
        s = sum(int(bits[i]) * int(bits[i + m]) for i in range(m))
        par += v * (-1) ** s
    return par / n


def main(force=False):
    if OUT.exists() and not force:
        print(open(OUT).read()); return
    t = load_target("ibm_kingston")
    res = {}
    for v in ("V0", "V1"):
        plan = json.load(open(PLAN / f"plan_{v}.json"))
        circs = qpy.load(open(PLAN / f"plan_{v}.qpy", "rb"))
        for e in plan["circuits"]:
            key = e["name"].rsplit("_", 2)[0] if False else "_".join(e["name"].split("_")[:2])
            if key not in F_MEAS or not e["name"].endswith(STATE):
                continue
            t0 = time.time()
            ideal, _ = run_noisy(circs[e["index"]], t, 4000, noise=False, idle=False)
            nq0 = len({q for ins in circs[e["index"]].data for q in ins.qubits})
            noisy, act = run_noisy(circs[e["index"]], t, SHOTS if nq0 <= 14 else 3000)
            zi, zn = zval(ideal, e), zval(noisy, e)
            res[f"{v}:{key}"] = dict(n2q=e["n2q"], nq=len(act), z_theory=e["z_ideal"], z_ideal_sim=zi, z_noisy=zn,
                                     f_aer=zn / e["z_ideal"], f_meas=F_MEAS[key][0 if v == "V0" else 1])
            print(v, key, res[f"{v}:{key}"], f"{time.time()-t0:.0f}s", flush=True)
            tmp = OUT.with_suffix(".tmp"); json.dump(res, open(tmp, "w"), indent=1); tmp.replace(OUT)


if __name__ == "__main__":
    main("--force" in sys.argv)
