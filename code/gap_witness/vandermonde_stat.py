"""Shot and time budget for QPU for Vandermonde protocol (multicopy) with f_k from Aer simulation (data/multicopy_F.json).
States: (i) non-degenerate chessboard from grid with smallest N_5sigma, (ii) grid median, (iii) rho_ico (degenerate, r=1 -> only m_1, one copy), (iv) degenerate chessboard with smallest N_5sigma.
Model: m^_k = (average X)/f_k, variance per shot = P(ab)/f_k^2 (P(ab) ~ m_1, upper), optimal shot split (Neyman),
own values from I_k = Tr rho^k (k=2..r) via Hadamard test (variance per shot 1/f_k^2), propagation through Jacobian dF/dI (numerically). Systematics: relative calibration error of f_k (1% and 3%) -> |dF| = sqrt(sum (c_k m_k df_k/f_k)^2).
Time: t = N_shots * 293 us / n_tiles + 45 ms * n_circuits; n_tiles = floor(156 / (1.3 * physical_qubits)).
Result -> data/vandermonde_stat.json."""
import sys, json
import numpy as np
from common_F import *

OUT = DANE / "vandermonde_stat.json"
log = log_to(LOGI / "vandermonde_stat.log")


def F_of(lam, m):
    r_ = len(lam)
    V = np.array([[l ** k for l in lam] for k in range(1, r_ + 1)])
    c = np.linalg.solve(V.T, np.ones(r_))
    return 1 - c @ m, c


def lam_from_I(I, r_):
    """eigenvalues (non-zero r, summing to 1) from power sums I_2..I_r via Newton identities."""
    p = [1.0] + list(I)                      # p_1 = 1, p_k = I_k
    e = [1.0]
    for k in range(1, r_ + 1):
        s = sum((-1) ** (i - 1) * e[k - i] * p[i - 1] for i in range(1, k + 1))
        e.append(s / k)
    coef = [(-1) ** k * e[k] for k in range(r_ + 1)]
    return np.sort(np.real(np.roots(coef)))[::-1]


def budget(lam_all, m, P_ab, f, tag):
    """lam_all: various non-zero eigenvalues (r_), m: m_1..m_r, f: f_1..f_r (f_1 for a single copy)."""
    r_ = len(lam_all)
    Fv, c = F_of(lam_all, m)
    s_m = np.sqrt(P_ab) / f[:r_]                               # sd per shot m_k
    # eigenvalues from I_k (k = 2..r_), I_k = sum lam^k * multiplicity -> we take different (multiplicities in lam_all counted by m)
    I = np.array([np.sum(lam_all ** k) for k in range(2, r_ + 1)])
    J = np.zeros(len(I))
    for i in (range(len(I)) if r_ == 4 else []):   # degenerate: multiplicities unknown from I_k -> we skip (lower bound)
        h = 1e-7 * max(abs(I[i]), 1e-12)
        Ip = I.copy(); Ip[i] += h
        try:
            lp = lam_from_I(Ip, r_)
            J[i] = (F_of(lp, m)[0] - Fv) / h
        except Exception:
            J[i] = np.nan
    s_I = 1 / f[1:r_] if r_ > 1 else np.array([])
    # Neyman: N_tot = 25 (sum |g_j| s_j)^2 / F^2
    terms = np.concatenate([np.abs(c) * s_m, np.abs(J) * s_I])
    N5 = 25 * terms.sum() ** 2 / Fv ** 2
    N5_bez_I = 25 * (np.abs(c) * s_m).sum() ** 2 / Fv ** 2
    sys1 = float(np.sqrt(np.sum((c * m * 0.01) ** 2)))
    sys3 = 3 * sys1
    out = dict(tag=tag, r=r_, F=float(Fv), c=c.tolist(), c_l1=float(np.abs(c).sum()), J_I=J.tolist(),
               N5=float(N5), N5_bez_I=float(N5_bez_I), sys_dF_1proc=sys1, sys_dF_3proc=sys3,
               sys_do_F_1proc=sys1 / Fv)
    return out


def main():
    mk = json.load(open(DANE / "multicopy_F.json"))
    th = json.load(open(DANE / "theory_F.json"))
    ck = json.load(open(DANE / "theory_F_chessboards.ckpt.json"))
    res = {}
    for bk in ("ibm_aachen", "ibm_kingston"):
        f = np.array([mk[f"{bk}_k{k}"]["f"] for k in (1, 2, 3, 4)])
        qf = np.array([mk[f"{bk}_k{k}"]["kubity_fiz"] for k in (1, 2, 3, 4)])
        tiles = np.floor(156 / (1.3 * qf)).astype(int)
        ok = {k: v for k, v in ck.items() if "F" in v}
        nd = {k: v for k, v in ok.items() if v["n_distinct"] == 4}
        dg = {k: v for k, v in ok.items() if v["n_distinct"] < 4}
        best_nd = min(nd, key=lambda k: nd[k]["N5"]); best_dg = min(dg, key=lambda k: dg[k]["N5"])
        med = sorted(ok, key=lambda k: ok[k]["N5"])[len(ok) // 2]
        cases = {"szach_niezdeg_najlepsza": ok[best_nd], "szach_mediana": ok[med], "szach_zdeg_najlepsza": ok[best_dg]}
        rows = {}
        for nm, v in cases.items():
            lam = np.array(v["lam"]); dist = []
            for l in lam:
                if not dist or abs(dist[-1] - l) > 1e-7:
                    dist.append(l)
            dist = np.array(dist); m = np.array(v["m"])
            b = budget(dist, m, P_ab=min(1.0, 2 * m[0]), f=f, tag=nm)
            r_ = b["r"]
            # time: shots split proportionally to variance share; we conservatively tile for the largest k
            t_s = b["N5"] * 293e-6 / tiles[r_ - 1]
            b.update(stan=[k for k in ck if ck[k] is v][0], tiles=int(tiles[r_ - 1]), qpu_s=float(t_s), qpu_dni=float(t_s / 86400))
            rows[nm] = b
            log(f"[{bk}] {nm} ({b['stan']}): r = {r_}, F = {b['F']:.2e}, ||c||_1 = {b['c_l1']:.1e}, N_5sigma = {b['N5']:.2e} "
                f"(without lambda error {b['N5_bez_I']:.2e}), tiles {b['tiles']}, QPU {t_s:.2e} s; "
                f"systematics 1 % f_k -> dF = {b['sys_dF_1proc']:.2e} ({b['sys_do_F_1proc']:.1f} x F)")
        # rho_ico: r = 1 (single eigenvalue 1/4): F(a,b) = 1 - 4 m_1 -> one copy (version with promise)
        m1 = mk["sonda"]["m1_rho"]
        N5 = 25 * 16 * m1 * (1 - m1) / (1 / 9) ** 2
        rows["ico_obietnica"] = dict(F=1 / 9, N5=N5, qpu_s=N5 * 293e-6 / 23,
                                     uwaga="only with the promise of a 4×1/4 spectrum; under noise weighted (+5 eps/9), not a witness")
        log(f"[{bk}] rho_ico with promise: N_5sigma = {N5:.0f} shots (1 copy) -- NO certificate (theory_F [4])")
        res[bk] = dict(f=f.tolist(), kubity_fiz=qf.tolist(), kafelki=tiles.tolist(), przypadki=rows)
    atomic_json(OUT, res)
    log("->", OUT)


if __name__ == "__main__":
    main()
