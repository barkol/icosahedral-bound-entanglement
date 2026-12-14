"""
Numerical verification and adversarial attack on the F gap boundaries (bounds.py).

For each job (rho state, subspace P) we compute:
  * our LOWER bounds with F_lb (DPS-2, strict lower bound of the gap) and omega = Tr(P_K rho),
  * LOWER bounds from PPT relaxation and DPS-2 (shadow distance, R_g, R_r, 1 - max Fid, upper BSA),
  * UPPER bounds from explicit separable decompositions (column generation + precise evaluation).
Successful attack <=> our bound > upper (explicit) + 1e-9   (then the bound is FALSE).
Consistency check: our bound <= DPS-2 + 1e-6 (witness from F_lb is non-negative on DPS-2 set).

Run: python verification.py [--workers 8] [--smoke]. Parts in data/parts/<id>.json (resumable: existing ones are skipped). Log: logs/verification.log.
"""
import argparse, json, os, sys, time, traceback
from pathlib import Path

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bounds import *  # noqa
from bounds import _bos_iso

CZ = HERE / "data" / "parts"; CZ.mkdir(parents=True, exist_ok=True)
(HERE / "logs").mkdir(exist_ok=True)
LOG = HERE / "logs" / "verification.log"


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a") as f:
        f.write(s + "\n")


def F_dps2(PK):
    """min Tr(PK sigma) over states with 2-boson PPT extension (complex) = LOWER bound F."""
    import cvxpy as cp
    V = _bos_iso(2, 3)
    X = cp.Variable((V.shape[1], V.shape[1]), hermitian=True)
    Om = V @ X @ V.T
    dims = [3, 3, 3]
    red = cp.partial_trace(Om, dims, axis=2)
    cons = [X >> 0, cp.real(cp.trace(X)) == 1, cp.partial_transpose(Om, dims, axis=2) >> 0,
            cp.partial_transpose(cp.partial_transpose(Om, dims, axis=1), dims, axis=2) >> 0]
    pr = cp.Problem(cp.Minimize(cp.real(cp.trace(PK @ red))), cons); pr.solve(solver="MOSEK")
    assert pr.status == "optimal"
    return float(pr.value) - 1e-9          # margin for solver tolerance (conservative lower)


# ------------------------------------------------------------------------------------------ podprzestrzenie
def chess_grid_best():
    best = []
    for a, b, c, d, m, n in itertools.product(range(1, 5), range(1, 5), range(1, 5), range(1, 5), range(1, 4), range(1, 4)):
        if m * n == a * b:
            continue
        r = rho_chess(a, b, c, d, m, n)
        if np.linalg.eigvalsh(ptA(r)).min() < -1e-10 or np.sum(np.linalg.eigvalsh(r) > 1e-9) != 4:
            continue
        P = range_proj(r)
        F = F_upper(np.eye(9) - P, starts=8, iters=200, seed=1)[0]
        best.append((F, (a, b, c, d, m, n)))
    best.sort()
    return best


def random_real_subspace(r, seed):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((9, r)))
    return Q @ Q.T


def subspaces(smoke=False):
    S = {"ico": P_ico(), "tiles": P_tiles(), "pyramid": P_pyramid()}
    if smoke:
        return S, {}
    ck = HERE / "data" / "chess_grid_F.json"
    if ck.exists():
        g = json.load(open(ck))
    else:
        g = [[f, list(p)] for f, p in chess_grid_best()]
        json.dump(g, open(ck, "w"))
    info = {"chess_grid_n": len(g), "chess_F_max": g[-1], "chess_F_med": g[len(g) // 2], "chess_F_min": g[0]}
    S["chess_max"] = range_proj(rho_chess(*g[-1][1]))
    S["chess_med"] = range_proj(rho_chess(*g[len(g) // 2][1]))
    S["rand4a"] = random_real_subspace(4, 11)
    S["rand4b"] = random_real_subspace(4, 12)
    S["rand3"] = random_real_subspace(3, 13)
    S["rand2"] = random_real_subspace(2, 14)
    return S, info


# ------------------------------------------------------------------------------------------ tasks
def rand_state_in(Pr, rng, rank=None):
    Q = np.linalg.eigh(Pr)[1][:, np.linalg.eigvalsh(Pr) > 0.5]
    k = Q.shape[1]; rank = rank or rng.integers(1, k + 1)
    G = rng.standard_normal((k, rank))
    s = Q @ G @ G.T @ Q.T
    return s / np.trace(s)


def tasks(S, Fl, smoke=False):
    T = []
    I9 = np.eye(9)
    # A: table of named states
    for p in ([0.0, 0.14] if smoke else [0.0, 0.05, 0.10, 0.14, 0.175, 0.2, 0.25]):
        T.append(("A_ico_p%.3f" % p, "ico", (1 - p) * S["ico"] / 4 + p * I9 / 9))
    if smoke:
        return T
    for nm in ("tiles", "pyramid"):
        for p in (0.0, 0.02, 0.05, 0.10):
            T.append((f"A_{nm}_p{p:.3f}", nm, (1 - p) * S[nm] / 4 + p * I9 / 9))
        for f in (0.0, 0.5):
            T.append((f"A_{nm}_sstar_w{f:.1f}F", nm, rho_omega(S[nm], f * Fl[nm])))
        T.append((f"A_{nm}_sstar_F", nm, sigma_star(S[nm], Fl[nm])))
    for nm in ("chess_max", "chess_med"):
        r = int(round(np.trace(S[nm])))
        for p in (0.0, 0.02):
            T.append((f"A_{nm}_p{p:.3f}", nm, (1 - p) * S[nm] / r + p * I9 / 9))
    # B: attack -- random states with omega weight outside R
    for nm, P in S.items():
        PK = I9 - P; F = Fl[nm]
        if F <= 1e-6:
            continue
        rng = np.random.default_rng(abs(hash(nm)) % 2**31 if False else sum(map(ord, nm)))   # deterministycznie
        for j in range(12):
            typ = j % 3
            if typ == 0:     # blokowo-diagonalny
                w = rng.uniform(0, F)
                rho = (1 - w) * rand_state_in(P, rng) + w * rand_state_in(PK, rng)
            elif typ == 1:   # with coherences between R and R^perp
                k = int(rng.integers(1, 10))
                G = P @ rng.standard_normal((9, k)) + rng.uniform(0, 0.5) * PK @ rng.standard_normal((9, k))
                rho = G @ G.T; rho /= np.trace(rho)
            else:            # pure, close to R (candidate for extremum E_G)
                u = rand_state_in(P, rng, rank=1); v = rand_state_in(PK, rng, rank=1)
                uu = np.linalg.eigh(u)[1][:, -1]; vv = np.linalg.eigh(v)[1][:, -1]
                x = rng.uniform(0, F)
                psi = np.sqrt(1 - x) * uu + np.sqrt(x) * vv
                rho = np.outer(psi, psi)
            T.append((f"B_{nm}_{j:02d}", nm, rho))
    return T


def run_task(args):
    tid, nm, rho, P, F_lb, F_ub, rounds = args
    out_f = CZ / f"{tid}.json"
    if out_f.exists():
        return tid, "skip"
    t0 = time.time()
    try:
        PK = np.eye(9) - P; r = int(round(np.trace(P)))
        w = float(np.trace(PK @ rho))
        ours = all_bounds(F_lb, w, r, 9)
        outer = {}
        for kind in ("dps2",):
            outer[kind] = dict(D_tr=sdp_trace_distance(rho, kind), R_g=sdp_Rg(rho, kind), R_r=sdp_Rr(rho, kind),
                               EG=1 - sdp_maxfid(rho, kind), BSA_sep=sdp_bsa_sep(rho, kind))
        rng = np.random.default_rng(sum(map(ord, tid)))
        inner = inner_measures(rho, rng, rounds=rounds)
        pairs = [("D_tr", "D_tr"), ("R_g", "R_g"), ("R_r", "R_r"), ("E_G", "EG"), ("E_R", "ER")]
        broken = {a: float(ours[a] - inner[b]) for a, b in pairs if ours[a] > inner[b] + 1e-9}
        if ours["BSA_sep_max"] < inner["BSA_sep"] - 1e-9:
            broken["BSA"] = float(inner["BSA_sep"] - ours["BSA_sep_max"])
        incons = {a: float(ours[a] - outer["dps2"][b]) for a, b in pairs[:4]
                  if ours[a] > outer["dps2"][b] + (1e-4 if a == "E_G" else 1e-6)}   # SDP wiernosci: precyzja ~1e-5
        res = dict(id=tid, subspace=nm, r=r, F_lb=F_lb, F_ub=F_ub, omega=w, ours=ours, outer=outer, inner=inner,
                   broken=broken, inconsistent_vs_dps2=incons, rank=int(np.sum(np.linalg.eigvalsh(rho) > 1e-9)),
                   lam_min_ptA=float(np.linalg.eigvalsh(ptA(rho)).min()), t=time.time() - t0)
        tmp = out_f.with_suffix(".tmp")
        json.dump(res, open(tmp, "w"), indent=1, default=float); os.replace(tmp, out_f)
        return tid, f"ok {time.time()-t0:.0f}s broken={broken} incons={incons}"
    except Exception:
        return tid, "ERR " + traceback.format_exc()[-800:]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--rounds", type=int, default=80)
    ap.add_argument("--reverse", action="store_true", help="reverse order (second node)")
    a = ap.parse_args()
    log("=== start", vars(a))
    S, info = subspaces(a.smoke)
    Fl, Fu = {}, {}
    fck = HERE / "data" / ("F_subspace_smoke.json" if a.smoke else "F_subspace.json")
    old = json.load(open(fck)) if fck.exists() else {}
    for nm, P in S.items():
        if nm in old:
            Fl[nm], Fu[nm] = old[nm]["F_lb"], old[nm]["F_ub"]; continue
        PK = np.eye(9) - P
        Fu[nm] = F_upper(PK, starts=400 if not a.smoke else 50, seed=5)[0]
        Fl[nm] = F_dps2(PK)
        old[nm] = dict(F_lb=Fl[nm], F_ub=Fu[nm], r=int(round(np.trace(P))), gap_ub_minus_lb=Fu[nm] - Fl[nm])
        json.dump(dict(old, **{"_info": info}), open(fck, "w"), indent=1, default=float)
        log(f"  F[{nm}]: lb(DPS2)={Fl[nm]:.10g} ub(alt-min)={Fu[nm]:.10g}")
    # F_lb to limits: min(DPS-2, alt-min) - 1e-6. Solver DPS can exceed the true minimum by ~2e-8
    # (observed: chess_max, chess_med, rand4a), so a margin of 1e-6 is conservative relative to MOSEK tolerance.
    for nm in Fl:
        Fl[nm] = min(Fl[nm], Fu[nm]) - 1e-6
    T = tasks(S, Fl, a.smoke)
    log(f"  zadan: {len(T)}")
    jobs = [(tid, nm, rho, S[nm], Fl[nm], Fu[nm], a.rounds if not a.smoke else 30) for tid, nm, rho in T]
    if a.reverse:
        jobs = jobs[::-1]
    if a.workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(a.workers) as pool:
            for tid, msg in pool.imap_unordered(run_task, jobs):
                log(f"  {tid}: {msg}")
    else:
        for j in jobs:
            tid, msg = run_task(j); log(f"  {tid}: {msg}")
    log("=== end")


if __name__ == "__main__":
    main()
