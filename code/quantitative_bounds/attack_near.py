"""Attack at the edge: states rho = rho_omega + eps*X (X random, real, traceless, with Tr(P_K X) = 0, rho >= 0) for
subspace ico (where boundaries are exact) and Tiles/Pyramid. For ico the true value is very close to the boundary,
so this is the sharpest test: explicit separable decomposition (generating columns, starting from 10 triple-axis products)
cannot go below the boundary. Result: data/attack_near.json (parts data/parts_near/, resumable)."""
import json, os, sys, time
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from bounds import *
CZ = HERE / "data" / "parts_near"; CZ.mkdir(parents=True, exist_ok=True)
Fj = json.load(open(HERE / "data" / "F_subspace.json"))
S = {"ico": P_ico(), "tiles": P_tiles(), "pyramid": P_pyramid()}
sym = json.load(open(HERE / "data" / "symmetry_A5.json")); D = np.array(sym["D"]); tau = {int(k): v for k, v in sym["tau"].items()}
INIT_ICO = [np.outer(np.kron(D[j], D[tau[j]]), np.kron(D[j], D[tau[j]])) for j in range(10)]


def make(nm, k):
    rng = np.random.default_rng(1000 + k + 100 * len(nm))
    P = S[nm]; PK = np.eye(9) - P; F = min(Fj[nm]["F_lb"], Fj[nm]["F_ub"]) - 1e-6
    w = rng.uniform(0.0, 0.9) * F
    r0 = rho_omega(P, w)
    X = rng.standard_normal((9, 9)); X = X + X.T
    X -= np.trace(X) / 9 * np.eye(9)
    c = np.trace(PK @ X)                       # remove component changing omega: X -> X - c (P_K/5 - P/4)
    X -= c * (PK / 5 - P / 4)
    lam = np.linalg.eigvalsh(r0).min(); xn = np.abs(np.linalg.eigvalsh(X)).max()
    eps = rng.uniform(0.2, 0.95) * lam / xn if lam > 1e-12 else 0.0
    if lam <= 1e-12:                           # omega = 0: disturbance inside R
        X = P @ X @ P; X -= np.trace(X) / 4 * P; eps = 0.9 * 0.25 / np.abs(np.linalg.eigvalsh(X)).max()
    return r0 + eps * X, F


def run(arg):
    nm, k = arg
    f = CZ / f"{nm}_{k:02d}.json"
    if f.exists():
        return f.name, "skip"
    rho, F = make(nm, k); w = float(np.trace((np.eye(9) - S[nm]) @ rho))
    ours = all_bounds(F, w, 4, 9)
    inner = inner_measures(rho, np.random.default_rng(k), rounds=60, init=INIT_ICO if nm == "ico" else None)
    m = {a: inner[b] - ours[a] for a, b in [("D_tr", "D_tr"), ("R_g", "R_g"), ("R_r", "R_r"), ("E_G", "EG"), ("E_R", "ER")]}
    m["BSA"] = ours["BSA_sep_max"] - inner["BSA_sep"]
    res = dict(id=f.stem, omega=w, F=F, lam_min=float(np.linalg.eigvalsh(rho).min()), ours=ours, inner=inner, margin=m,
               broken={a: v for a, v in m.items() if v < -1e-9})
    tmp = f.with_suffix(".tmp"); json.dump(res, open(tmp, "w"), default=float, indent=1); os.replace(tmp, f)
    return f.name, f"min margin {min(m.values()):.2e} broken={res['broken']}"


if __name__ == "__main__":
    import multiprocessing as mp
    jobs = [(nm, k) for nm in ("ico", "tiles", "pyramid") for k in range(16 if nm == "ico" else 6)]
    with mp.get_context("fork").Pool(12) as pool:
        for a, b in pool.imap_unordered(run, jobs):
            print(time.strftime("%H:%M:%S"), a, b, flush=True)
    R = [json.load(open(f)) for f in sorted(CZ.glob("*.json"))]
    out = dict(n=len(R), broken=[r["id"] for r in R if r["broken"]],
               min_margin={nm: {a: min(r["margin"][a] for r in R if r["id"].startswith(nm)) for a in R[0]["margin"]}
                           for nm in ("ico", "tiles", "pyramid")})
    json.dump(out, open(HERE / "data" / "attack_near.json", "w"), indent=1, default=float)
    print(json.dumps(out, default=float))
