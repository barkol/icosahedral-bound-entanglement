"""Audit of strict certificate: recompute components with authors' code (import only, no write) and own fix:
||Delta_{S,perp}|| <= ||Delta|| requires TWO-SIDED Bernstein (dimension 2d), authors used one-sided (d = 9)."""
import os  # needed by the relative paths below
import sys, json, numpy as np
sys.dont_write_bytecode = True
SRC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../single_copy_experiment")) + "/"
sys.path.insert(0, SRC)
import analysis as A, strict as R
plan = json.load(open(SRC + "plan/plan.json")); K = np.load("data/K_from_bits.npy")
pj = A.Proj(plan["design"]); p = 0.14
comp = R.components(K, pj, p)
cert = R.certify(comp)
out = {"autorzy": {v: cert[v] for v in ("emp", "wst", "naj")}, "lam_hat_u": cert["lam_hat_u"], "reszta2": comp["reszta2"],
       "L5": comp["L5"], "L9": comp["L9"], "LW": comp["LW"]}
T, US, UP = comp["T"], comp["US"], comp["UP"]
lS = np.linalg.eigvalsh(US.conj().T @ T @ US).min(); lP = np.linalg.eigvalsh(UP.conj().T @ T @ UP).min()
nC = np.linalg.norm(US.conj().T @ T @ UP, 2)
for v in ("emp", "wst"):
    al = R.ALPHA5 - (R.ALPHA_VAR if v == "emp" else 0)
    # alpha split: S one-sided (al/3), full norm two-sided (al/3 each side -> d=9, al/3 twice = 2d, 2al/3)
    tS = R.bern_tau(comp[f"s2_5_{v}"], comp["L5"], 5, al / 3)
    t9 = R.bern_tau(comp[f"s2_9_{v}"], comp["L9"], 2 * 9, 2 * al / 3)
    a = lS - tS - comp["reszta2"]; b = lP - t9; c = nC + t9
    low = (a + b) / 2 - np.sqrt(((b - a) / 2) ** 2 + c ** 2)
    out[f"poprawka_{v}"] = dict(tau_S=tS, tau_9_dwustr=t9, lam_dolna=float(low), ppt=bool(low > 0))
    # without block: Weyl directly, two-sided not needed (one-sided 9 dim.)
    t9w = R.bern_tau(comp[f"s2_9_{v}"], comp["L9"], 9, al)
    out[f"weyl_bez_bloku_{v}"] = float(np.linalg.eigvalsh(T).min() - t9w)
    # how many times larger variance (e.g., underestimation) closes PPT?
    for f in (1.5, 2.0, 3.0):
        tSf = R.bern_tau(f * comp[f"s2_5_{v}"], comp["L5"], 5, al / 3)
        t9f = R.bern_tau(f * comp[f"s2_9_{v}"], comp["L9"], 18, 2 * al / 3)
        a = lS - tSf - comp["reszta2"]; b = lP - t9f; c = nC + t9f
        out[f"poprawka_{v}_wariancja_x{f}"] = float((a + b) / 2 - np.sqrt(((b - a) / 2) ** 2 + c ** 2))
out["lam_S"], out["lam_perp"], out["norm_cross"] = float(lS), float(lP), float(nC)
json.dump(out, open("data/a6_strict.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
