"""What Vandermonde's protocol would read (versions for degenerate spectrum rho_ico) on a FACTUALLY prepared state
in task db0cks6p9f3c73dakfeg (p = 0, rho_c from linear tomography, bootstrap after shots B = 300). Environment envs/ml.
Probe (a*, b*) = minimizer of the gap of the ideal state (fixed from above). Estimators (without shot noise multikopii):
  V0: 1 - 4 m1                (lambda = 1/4 from theory, one copy)
  V1: 1 - m1^2 / m2           (augmented protocol k = 1, 2; lambda eliminated)
  V2: 1 - m1 / I2             (lambda = Tr rho^2, single eigenvalue -> I2 = lambda)
  V4: Vandermonde r = 4 with 4 largest eigenvalues of rho_c and m1..m4 (non-degenerate general variant)
or and F(P4^) and 1 - <ab|P4^|ab> for comparison. Result -> data/prediction_on_data.json."""
import sys, json
import numpy as np
from common_F import *

sys.path.insert(0, str(MUX))
import analysis as A
from zero_cost import state_parts, P_RANGE

OUT = DANE / "prediction_on_data.json"
log = log_to(LOGI / "prediction_on_data.log")


def ests(rc, pr):
    m = np.array([np.real(pr.conj() @ np.linalg.matrix_power(rc, k) @ pr) for k in range(1, 5)])
    I2 = float(np.real(np.trace(rc @ rc)))
    P4, w = range_proj(rc, rank=4)
    lam = w[:4]
    if np.ptp(lam) > 1e-7:
        V = np.array([[l ** k for l in lam] for k in range(1, 5)])
        c = np.linalg.solve(V.T, np.ones(4)); v4 = 1 - c @ m; kap = float(np.linalg.cond(V))
    else:                                   # degenerate spectrum: reduced system r = 1
        v4 = 1 - m[0] / lam[0]; kap = 1.0
    return dict(V0=1 - 4 * m[0], V1=1 - m[0] ** 2 / m[1], V2=1 - m[0] / I2, V4=v4, kappa4=kap,
                P4_sonda=float(1 - np.real(pr.conj() @ P4 @ pr)), m1=m[0], m2=m[1], I2=I2)


def main():
    r = ikosaedr()
    F, (a, b) = F_numeric(np.eye(9) - 4 * r, starts=200, return_vec=True)
    pr = np.kron(a, b)
    plan = json.load(open(MUX / "plan" / "plan.json")); design = plan["design"]; pj = A.Proj(design)
    K, h = A.load_counts(MUX / "results" / f"{JOB}.npz")
    assert h == plan["plan_hash"]

    def rc_of(Kx):
        E, _ = state_parts(Kx, pj)
        r9 = A.code9(A.rho_from(A.mix_expect(E, pj, 0.0))); rc = r9 / np.trace(r9)
        return (rc + rc.conj().T) / 2
    ideal = ests(r, pr)
    log("idealnie: " + ", ".join(f"{k} {v:.5f}" for k, v in ideal.items()))
    for k in ("V0", "V1", "V2", "V4"):
        if abs(ideal[k] - F) > 1e-6:
            raise SystemExit(f"ERROR: {k} on ideal state {ideal[k]} != F")
    rc = rc_of(K)
    pt = ests(rc, pr)
    rng = np.random.default_rng(5); bs = []
    for i in range(300):
        bs.append(ests(rc_of(A.resample(K, rng)), pr))
    sd = {k: float(np.std([x[k] for x in bs], ddof=1)) for k in pt}
    log("data (p = 0): " + ", ".join(f"{k} {pt[k]:.5f} +- {sd[k]:.5f}" for k in pt))
    # white noise model for comparison
    wb = []
    for e in (0.02, 0.05, 0.1):
        re = (1 - e) * r + e * np.eye(9) / 9
        wb.append(dict(eps=e, **ests(re, pr)))
    atomic_json(OUT, dict(F_ideal=F, idealnie=ideal, dane=pt, sd_boot=sd, B=300, szum_bialy=wb))
    log("->", OUT)


if __name__ == "__main__":
    main()
