"""Visibility threshold v* of the measured state and its bootstrap error (Methods, "Single-copy experiment").
v* is the largest v for which v rho_c + (1 - v) I/9 has a PPT symmetric extension of level 2, with rho_c the 9 x 9
estimate at p = 0.14 (single-copy job db0cks6p9f3c73dakfeg on ibm_aachen).
Step 1 (numpy): rho_c for the data and for 1000 replicas of the shot bootstrap (seed 11) and of the two-stage
bootstrap (seed 12) -> out/replicas_rho9.npz.  Step 2 (cvxpy + MOSEK): v* of every matrix, in chunks of 50 replicas
stored in out/ckpt_vstar/ (resumable) -> out/vstar_bootstrap.json.  Run after code/prepare_workspace.py:
    python code/single_copy_window/vstar_bootstrap.py"""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.path.join(HERE, ".."))
sys.path.insert(0, "single_copy_numbers/lib"); sys.dont_write_bytecode = True
import numpy as np, analysis as A
from common import PLAN, WYNIKI
OUT = os.path.join(HERE, "out"); CK = os.path.join(OUT, "ckpt_vstar"); os.makedirs(CK, exist_ok=True); B = 1000
f2 = os.path.join(OUT, "replicas_rho9.npz")
if not os.path.exists(f2):
    plan = json.load(open(PLAN / "plan.json")); pj = A.Proj(plan["design"])
    K, h = A.load_counts(WYNIKI / "db0cks6p9f3c73dakfeg.npz")
    def rho9(Kb, sets=None):
        e0, e1, Ainv = A.readout_cal(Kb, pj); E, Fm = A.slot_expect(A.slot_freqs(Kb, pj), Ainv, pj)
        return A.code9(A.rho_from(A.mix_expect(E, pj, 0.14, sets)))
    out = dict(data=rho9(K))
    for mode, seed in (("shots", 11), ("two_stage", 12)):
        rng = np.random.default_rng(seed); L = []
        for b in range(B):
            Kb = A.resample(K, rng); sets = None
            if mode == "two_stage":
                sets = [list(rng.choice(pj.per_state[j], len(pj.per_state[j]), replace=True)) if j < 4 else pj.per_state[j] for j in range(13)]
            L.append(rho9(Kb, sets))
        out[mode] = np.array(L); print(mode, "replicas done", flush=True)
    np.savez_compressed(f2 + ".tmp.npz", **out); os.replace(f2 + ".tmp.npz", f2)
D = np.load(f2)
import cvxpy as cp
v = cp.Variable(); X = cp.Variable((27, 27), hermitian=True); R = cp.Parameter((9, 9), hermitian=True)
Pm = np.zeros((27, 27))
for a in range(3):
    for b in range(3):
        for c in range(3):
            Pm[9 * a + 3 * c + b, 9 * a + 3 * b + c] = 1
prob = cp.Problem(cp.Maximize(v), [X >> 0, cp.partial_trace(X, [3, 3, 3], 2) == v * R + (1 - v) * np.eye(9) / 9, Pm @ X @ Pm.T == X,
                                   cp.partial_transpose(X, [3, 3, 3], 0) >> 0, cp.partial_transpose(X, [3, 3, 3], 2) >> 0])
def vstar(r9):
    r9 = r9 / np.trace(r9); R.value = (r9 + r9.conj().T) / 2
    prob.solve(solver="MOSEK", mosek_params={"MSK_IPAR_NUM_THREADS": 1})
    assert prob.status == "optimal", prob.status
    return float(v.value)
v0 = vstar(D["data"]); print("v* (data):", v0, flush=True); res = {}
for mode in ("shots", "two_stage"):
    vals = []
    for part in range(len(D[mode]) // 50):
        fp = os.path.join(CK, f"{mode}_{part:02d}.json")
        if not os.path.exists(fp):
            loc = [vstar(r) for r in D[mode][50 * part:50 * part + 50]]
            json.dump(loc, open(fp + ".tmp", "w")); os.replace(fp + ".tmp", fp)
        vals += json.load(open(fp))
        print(mode, part + 1, "sd %.5f" % np.std(vals, ddof=1), time.strftime("%H:%M:%S"), flush=True)
    vals = np.array(vals)
    res[mode] = dict(B=len(vals), sd=float(vals.std(ddof=1)), mean=float(vals.mean()), max=float(vals.max()),
                     fraction_v_ge_1=float((vals >= 1 - 1e-7).mean()), z=float((1 - v0) / vals.std(ddof=1)))
    print(mode, res[mode], flush=True)
json.dump(dict(v_star=v0, p=0.14, **res), open(os.path.join(OUT, "vstar_bootstrap.json"), "w"), indent=1)
