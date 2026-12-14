"""Entanglement witness CCNR experiment with gap witness (article, section on the experimental certification).
Compute-if-missing -> entanglement_M.json (--force recomputes). Environment: python (design.py imports qiskit).
Experiment directory (single_copy_experiment) and gap study_F (gap_witness) are read-only.

Checks:
 [1] M (witness operator from projekt.ccnr_M16, planned) on code subspace == 7/6 I - 3/2 (I - P_range),
     P_range = 4 rho_ico; outside code M16 = 0.
 [2] On products: Tr[M |ab><ab|] <= 1 (CCNR) <=> <ab|(I-P)|ab> >= 1/9; random complex products + minimizer.
 [3] Same 7 Paulio settings: gap witness settings (theory_F.json) == ccnr_settings plan.
 [4] On data: W_main = 7/6 - 3/2 * omega(0.14), omega = weight outside range from zero_cost.json (different implementation).
 [5] Planned Bernstein bound Tr(M rho_bar) >= Wu_lower (a6_strict.json) -> omega_bar <= (7/6 - Wu_lower) 2/3.
"""
import sys, json, itertools, os
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
TU = Path(__file__).resolve().parent
WARSZ = TU.parent
MUX = WARSZ / "single_copy_experiment"
LF = WARSZ / "gap_witness" / "data"
AUD = WARSZ / "single_copy_audit" / "data"
OUT = TU / "identity_M.json"
JOB = "db0cks6p9f3c73dakfeg"


def main():
    if OUT.exists() and "--force" not in sys.argv:
        print("cache istnieje:", OUT); return
    sys.path.insert(0, str(MUX))
    import design as P
    M16, S1 = P.ccnr_M16()
    rho = np.load(MUX / "data" / "ensemble4.npz")["rho"]
    E = np.zeros((16, 9))
    for a in range(3):
        for b in range(3):
            E[a + 4 * b, 3 * a + b] = 1
    M9 = E.T @ M16 @ E
    Pr = 4 * rho
    I9 = np.eye(9)
    res = {}
    # [1]
    assert np.abs(Pr @ Pr - Pr).max() < 1e-12 and abs(np.trace(Pr) - 4) < 1e-12
    d1 = float(np.abs(M9 - (7 / 6 * I9 - 1.5 * (I9 - Pr))).max())
    poza = float(np.abs(M16 - E @ M9 @ E.T).max())
    res["max_diff_M"] = d1; res["M16_poza_kodem"] = poza; res["S1"] = S1
    print(f"[1] max|M - (7/6 I - 3/2 (I - P))| = {d1:.2e}; M16 poza kodem {poza:.1e}; ||R||_1 = {S1:.12f}")
    assert d1 < 1e-14 and poza < 1e-14
    # [2]
    rng = np.random.default_rng(20261004)
    n = 200000
    a = rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3)); a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = rng.standard_normal((n, 3)) + 1j * rng.standard_normal((n, 3)); b /= np.linalg.norm(b, axis=1, keepdims=True)
    v = np.einsum("ni,nj->nij", a, b).reshape(n, 9)
    tM = np.real(np.einsum("ni,ij,nj->n", v.conj(), M9, v))
    tK = np.real(np.einsum("ni,ij,nj->n", v.conj(), I9 - Pr, v))
    res["produkty_n"] = n; res["max_TrM_produkt"] = float(tM.max()); res["min_kernel_produkt"] = float(tK.min())
    res["max_diff_afiniczna_produkty"] = float(np.abs(tM - (7 / 6 - 1.5 * tK)).max())
    # minimizer (alternating) -> value 1/9, Tr M = 1
    sys.path.insert(0, str(WARSZ / "gap_witness"))
    from common_F import F_numeric
    Fn, (a0, b0) = F_numeric(I9 - Pr, starts=200, return_vec=True)
    v0 = np.kron(a0, b0)
    res["F_num"] = Fn; res["TrM_minimalizator"] = float(np.real(v0.conj() @ M9 @ v0))
    print(f"[2] {n} produktow: max Tr[M ab] = {tM.max():.6f} (<= 1), min <ab|K|ab> = {tK.min():.6f} (>= 1/9); "
          f"minimalizator: F = {Fn:.15f}, Tr M = {res['TrM_minimalizator']:.15f}")
    assert tM.max() <= 1 + 1e-12 and tK.min() >= 1 / 9 - 1e-12 and abs(Fn - 1 / 9) < 1e-12
    # [3]
    T = json.load(open(LF / "theory_F.json"))
    plan = json.load(open(MUX / "plan" / "plan.json"))
    SET = ["".join(s) for s in itertools.product("XYZ", repeat=4)]
    cc = sorted(SET[i] for i in plan["design"]["ccnr_settings"])
    gap = sorted(T["swiadek"]["ustawienia"])
    res["ustawienia_ccnr"] = cc; res["ustawienia_luki"] = gap; res["te_same_ustawienia"] = cc == gap
    print(f"[3] CCNR settings {cc}\n    gap settings {gap} -> {'the same' if cc == gap else 'DIFFERENT'}")
    # [4]
    ZK = json.load(open(LF / "zero_cost.json"))
    EXA = json.load(open(MUX / "results" / f"analysis_{JOB}.json"))
    F_CERT = T["swiadek"]["F_cert"]
    om = ZK["tabela_p"]["0.14"]["w"] + 0.1111111103                      # zero_cost.py: w = omega - F_CERT (constant 0.1111111103)
    W_pr = EXA["liniowa"]["W"]
    res["omega_0.14"] = om; res["W_main"] = W_pr; res["W_z_omega"] = 7 / 6 - 1.5 * om
    res["diff_W_dane"] = float(abs(W_pr - (7 / 6 - 1.5 * om)))
    print(f"[4] omega(0.14) = {om:.6f}; W(0.14) = {W_pr:.10f}, 7/6 - 3/2 omega = {7/6 - 1.5*om:.10f}, diff {res['diff_W_dane']:.1e}")
    assert res["diff_W_dane"] < 1e-9
    res["F_cert_dps2"] = F_CERT
    # [5]
    A6 = json.load(open(AUD / "a6_strict.json"))
    Wl = A6["autorzy"]["emp"]["Wu_dolna"]
    res["Bernstein_TrM_dolna"] = Wl; res["omega_bar_gorna_Bernstein"] = (7 / 6 - Wl) * 2 / 3
    print(f"[5] Tr(M rho_bar) >= {Wl:.6f} -> omega_bar <= {res['omega_bar_gorna_Bernstein']:.6f} < 1/9")
    assert res["omega_bar_gorna_Bernstein"] < 1 / 9
    tmp = OUT.with_suffix(".json.tmp"); json.dump(res, open(tmp, "w"), indent=1); os.replace(tmp, OUT)
    print("->", OUT)


if __name__ == "__main__":
    main()
