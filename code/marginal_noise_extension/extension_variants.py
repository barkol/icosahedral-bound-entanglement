"""Marginal-noise Horodecki states (Discussion, "Full-rank states beyond the gap"): t_cert of the level-2 PPT symmetric extension,
variant 'swap' (Omega_{AB1B2} invariant under B1<->B2 only) vs 'bosonic' (supported on Sym^2(C^3) of B1B2).
t_cert = smallest t at which (1-t) rho_H(a) + t rho_A x rho_B has an extension (= largest t without one).
Computed (1) by direct SDP minimisation of t, (2) by bisection on feasibility, tol 1e-4.
Checkpoint: out/results_extension_variants.json rewritten after every (a, variant, method). Needs cvxpy + MOSEK.
    python code/marginal_noise_extension/extension_variants.py"""
import json, os, itertools, time, sys
import numpy as np, cvxpy as cp

HERE = os.path.dirname(os.path.abspath(__file__)); os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
OUT = os.path.join(HERE, "out", "results_extension_variants.json")
R = json.load(open(OUT)) if os.path.exists(OUT) else {}

def horodecki(a, swap_parties=False):
    M = np.zeros((9, 9))
    for i in (0, 4, 8):
        for j in (0, 4, 8):
            M[i, j] = a
    for i in (1, 2, 3, 5, 7):
        M[i, i] = a
    b = (1 + a) / 2; c = np.sqrt(1 - a * a) / 2
    M[6, 6] = b; M[8, 8] = b; M[6, 8] = M[8, 6] = c
    r = M / (8 * a + 1)
    if swap_parties:
        r = r.reshape(3, 3, 3, 3).transpose(1, 0, 3, 2).reshape(9, 9)
    return r

def marg(r):
    r4 = r.reshape(3, 3, 3, 3)
    return np.einsum("ijkj->ik", r4), np.einsum("ijil->jl", r4)

def sym_iso():
    kol = []
    for occ in itertools.combinations_with_replacement(range(3), 2):
        v = np.zeros(9)
        for p in set(itertools.permutations(occ)):
            v[p[0] * 3 + p[1]] = 1
        kol.append(v / np.linalg.norm(v))
    return np.kron(np.eye(3), np.array(kol).T)        # 27 x 18

SWAP = np.zeros((27, 27))
for a_, b1, b2 in itertools.product(range(3), repeat=3):
    SWAP[a_ * 9 + b2 * 3 + b1, a_ * 9 + b1 * 3 + b2] = 1
DIMS = [3, 3, 3]

def build(r0, sigma, variant, t_fixed=None, slack=None):
    sl = 0 if slack is None else slack
    if variant == "bosonic":
        V = sym_iso(); X = cp.Variable((18, 18), hermitian=True); Om = V @ X @ V.T; cons = [X - sl * np.eye(18) >> 0]
    else:
        Om = cp.Variable((27, 27), hermitian=True); cons = [Om - sl * np.eye(27) >> 0, SWAP @ Om @ SWAP.T == Om]
    t = cp.Variable() if t_fixed is None else t_fixed
    red = cp.partial_trace(Om, DIMS, axis=2)
    cons += [red == (1 - t) * r0 + t * sigma]
    cons += [cp.partial_transpose(Om, DIMS, axis=2) - sl * np.eye(27) >> 0,
             cp.partial_transpose(cp.partial_transpose(Om, DIMS, axis=2), DIMS, axis=1) - sl * np.eye(27) >> 0]
    if t_fixed is None:
        cons += [t >= 0, t <= 1]
    return t, cons

def tmin_direct(r0, sigma, variant):
    t, cons = build(r0, sigma, variant)
    pr = cp.Problem(cp.Minimize(t), cons); pr.solve(solver="MOSEK")
    return float(t.value), pr.status

def feasible(r0, sigma, variant, tv):
    """max slack s with all PSD blocks >= s*I; feasible iff s* >= -1e-9 (robust to near-boundary solver failures)."""
    s = cp.Variable()
    _, cons = build(r0, sigma, variant, t_fixed=tv, slack=s)
    pr = cp.Problem(cp.Maximize(s), cons + [s <= 1]); pr.solve(solver="MOSEK")
    return float(s.value) >= -1e-9

def tmin_bisect(r0, sigma, variant, tol=1e-4):
    lo, hi = 0.0, 0.3
    assert not feasible(r0, sigma, variant, lo) and feasible(r0, sigma, variant, hi)
    while hi - lo > tol:
        m = (lo + hi) / 2
        if feasible(r0, sigma, variant, m): hi = m
        else: lo = m
    return lo, hi

def save():
    json.dump(R, open(OUT + ".tmp", "w"), indent=1); os.replace(OUT + ".tmp", OUT)

AS = [0.2, 0.3, 0.5, 0.7, 0.9]
for swap_parties in (False, True):
    for a in AS:
        r0 = horodecki(a, swap_parties); A, B = marg(r0); sig = np.kron(A, B)
        for variant in ("bosonic", "swap"):
            key = f"a={a}|{variant}|{'BA' if swap_parties else 'AB'}"
            if key in R and "bisect" in R[key]:
                continue
            d = R.get(key, {})
            t0 = time.time()
            if "direct" not in d:
                d["direct"], d["status"] = tmin_direct(r0, sig, variant); R[key] = d; save()
            if not swap_parties:
                lo, hi = tmin_bisect(r0, sig, variant); d["bisect"] = [lo, hi]
            else:
                d["bisect"] = None
            d["sec"] = round(time.time() - t0, 1); R[key] = d; save()
            print(key, d, flush=True)
print("DONE")
