"""Budget for multiple copies of the actually used state (rho_ico, F = 1/9) with CALIBRATION of loss f_k (as in the companion paper:
reference states with same circuit structure in the same task). Loss costs only variance (~1/f^2)
plus calibration uncertainty (statistical) plus calibration model error (systematic delta = df/f).
Variants (probe (a*, b*) set from above):
  V1: F = 1 - m1^2/m2   (m1 one copy, m2 Hadamard test with CSWAP on 2 copies + ancilla, 9 qubits) -- protocol work
  V2: F = 1 - m1/I2     (I2 = Tr rho^2 destructive SWAP by Bella on 2 copies, 8 qubits, no ancilla and CSWAP)
Derivatives: V1: dF/dm1 = -2 m1/m2, dF/dm2 = m1^2/m2^2, dF/(df2/f2) = (1 - F); V2: -1/I2, m1/I2^2, (1 - F).
Variances per shot: m1: P(1-P) / f1^2 (readout mitigated); m2: P_ab/f2^2 (P_ab from Aer); calibration f2 on reference state
with ideal value m_ref (tuple member, Aer): relative sd = sqrt(P_ab)/(f2 m_ref sqrt N); I2: (1 - (f I2)^2)/f^2.
Time: 293 us per shot CIRCUIT; tiles parallel: 1 copy 23 (as in task), 2 copies floor(156/(1.3 n_phys)).
Optimal shot split (Neyman with cost): T = 293us (sum_i g_i sqrt(c_i))^2 / s_stat^2, s_stat^2 = s^2 - sys^2.
Result -> data/budget_calibration.json."""
import json
import numpy as np
from common_F import *

OUT = DANE / "budget_calibration.json"
log = log_to(LOGI / "budget_calibration.log")
US = 293e-6


def T_for(g, cost, s_tot, sys):
    if sys >= s_tot:
        return np.inf, None
    s = np.sqrt(s_tot ** 2 - sys ** 2)
    g = np.asarray(g); c = np.asarray(cost)
    T = US * (np.sum(g * np.sqrt(c))) ** 2 / s ** 2
    # N_i = (T/US) * g_i / sqrt(c_i) / sum(g sqrt c)
    N = (T / US) * g / np.sqrt(c) / np.sum(g * np.sqrt(c))
    return float(T), N.tolist()


def main():
    mk = json.load(open(DANE / "multicopy_F.json"))
    ob = json.load(open(DANE / "prediction_on_data.json"))
    F = 1 / 9; m1 = 2 / 9; m2 = 1 / 18; I2 = 0.25
    res = dict(stan="rho_ico", F=F, m1=m1, m2=m2, odczyt_na_danych=ob["dane"], warianty={})
    targets = {"F>0 przy 5 sigma": F / 5, "sd(F) = 0,005": 0.005, "sd(F) = 0,002": 0.002}
    for bk, f_I2 in (("ibm_aachen", 0.90), ("ibm_kingston", 0.87)):
        k1, k2 = mk[f"{bk}_k1"], mk[f"{bk}_k2"]
        f1, f2, Pab, mref = k1["f"], k2["f"], k2["P_ab_noisy"], k2["m_ideal"]
        tiles1 = 23; tiles2 = int(np.floor(156 / (1.3 * k2["kubity_fiz"]))); tilesI = int(np.floor(156 / (1.3 * 8)))
        # V1
        g1 = [2 * m1 / m2 * np.sqrt(m1 * (1 - m1)) / f1, m1 ** 2 / m2 ** 2 * np.sqrt(Pab) / f2,
              (1 - F) * np.sqrt(Pab) / (f2 * mref)]
        c1 = [1 / tiles1, 1 / tiles2, 1 / tiles2]
        # V2
        g2 = [1 / I2 * np.sqrt(m1 * (1 - m1)) / f1, m1 / I2 ** 2 * np.sqrt(1 - (f_I2 * I2) ** 2) / f_I2,
              (1 - F) * np.sqrt(1.0) / (f_I2 * 1.0)]        # calibration I2 on pure state (I2 = 1)
        c2 = [1 / tiles1, 1 / tilesI, 1 / tilesI]
        for nm, g, c in (("V1_augmentowany_CSWAP", g1, c1), ("V2_czystosc_Bell", g2, c2)):
            rows = {}
            for tn, s in targets.items():
                for d in (0.0, 0.01, 0.02, 0.03):
                    T, N = T_for(g, c, s, (1 - F) * d)
                    rows[f"{tn} | delta = {d:.0%}"] = dict(qpu_s=T, strzaly_obwodow=N)
            res["warianty"][f"{bk}:{nm}"] = dict(f1=f1, f2=f2 if nm.startswith("V1") else f_I2, P_ab=Pab, kafelki=[tiles1, tiles2 if nm.startswith("V1") else tilesI],
                                                g=list(map(float, g)), wyniki=rows,
                                                delta_max_dla_5sigma=float(F / 5 / (1 - F)))
            for k_, v in rows.items():
                if "5 sigma" in k_ or "0,005" in k_:
                    log(f"[{bk}] {nm}: {k_}: QPU {v['qpu_s']:.2f} s" if np.isfinite(v["qpu_s"]) else f"[{bk}] {nm}: {k_}: niemozliwe (sys >= cel)")
    log(f"boundary delta for 5 sigma at F > 0: {F/5/(1-F):.3f} (systematic alone cannot exceed F/5)")
    atomic_json(OUT, res)
    log("->", OUT)


if __name__ == "__main__":
    main()
