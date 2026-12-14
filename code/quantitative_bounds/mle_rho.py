"""MLE reconstruction rho_bar(p=0.14) from job db0cks6p9f3c73dakfeg (analysis.py code of the experiment, read-only).
Environment python (qiskit). Save: data/rho_c_mle_p014.npy (9x9, after code filter, normalized)."""
import json, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; MUX = HERE.parent / "single_copy_experiment"
sys.path.insert(0, str(MUX))
import analysis as A
design = json.load(open(MUX / "plan" / "plan.json"))["design"]
pj = A.Proj(design)
K, _ = A.load_counts(MUX / "results" / "db0cks6p9f3c73dakfeg.npz")
est, parts = A.estimate(K, pj, [0.14], return_parts=True)
rm, nit = A.mle(parts["Fm"], pj, 0.14, pj.mult * design["shots"])
print("MLE it.", nit, A.stats_rho(rm, pj))
r9 = A.code9(rm); tr = float(np.real(np.trace(r9)))
print("tr", tr, "max imag", np.abs(np.imag(r9)).max())
np.save(HERE / "data" / "rho_c_mle_p014.npy", r9 / tr)
