"""NULL CONTROL (null control F 20261004): PLANNED parameters. Identical to two_copy_experiment/parameters.py (design, calibration, estimator, bootstrap, DD) except: budget (46 s left -> 30 s conservative), target (rho0, separable, F = 0; target_null.py), decision rule (null rule N1/N2 + difference to the rho_ico job). Original docstring: PLANNED parameters of the experiment and its analysis (all of them enter the plan hash; plan.py --dry-run serialises PARAMS together with README.md (analysis plan part), data/probes.json, the template, the tiles and the circuits). Changing anything here after the dry-run changes the hash and --submit refuses."""

PARAMS = dict(
    # ---------------------------------------------------------------- budget
    budzet_kons_s=30.0,              # conservative QPU estimate of the whole job (293 us/shot + 45 ms/circuit) <= this
                                     # (= 46 s remaining on 04.10 12:52 - 15 s margin - 1 s; LIVE guard in --submit separate)
    shots_krok=50,                   # shots per circuit rounded down to a multiple of this
    # ---------------------------------------------------------------- probes and slot types
    cel="rho0 = Pi_R/4, R = J_A C^2 (x) J_B C^2 (Haar isometries, seed 20261004), members: orthonormal basis of R, "
        "Schmidt rank 2 with the Schmidt values of the rho_ico members, probe overlaps (9/8) p_i(rho_ico); "
        "P0 = (J_A e0, J_B e0) in R: F(P0) = 0, m1 = 1/4, m2 = 1/16 (target_null.py)",
    sondy=["P0"],                    # NULL CONTROL: P0 = product vector in the range of rho0 (F = 0).
                                     # [rho_ico job: P0 = (a*, b*) minimiser (F = 1/9).] The control probe P1 (F = 1/2, in
                                     # data/probes.json) is NOT measured: with the offset calibration below, splitting
                                     # the budget would push P0 below 5 sigma in the Aer model (decided before any data)
    # 2-copy cycle per tile (72 entries), every type in both ancilla variants (n = measure Z, f = X before measure):
    cykl2=dict(cel=dict(pary="16 member pairs (m_i, m_j)", powt=1),            # 16 x 2 variants = 32
               ref_v0=dict(pary=["chi1,chi2", "chi2,chi1", "chi1,chi3", "chi3,chi1"], powt=3),   # 4 x 2 x 3 = 24
               ref_f=dict(pary={"chi1,chi1": 4, "chi2,chi2": 2, "chi3,chi3": 2})),            # (4+2+2) x 2 = 16
    warianty=["n", "f"],
    cykl1=dict(czlony=6, ref=4),     # 1-copy cycle per tile: 4 members x 6 + chi1..chi3 x 4 = 36
    ref1=["chi1", "chi2", "chi3"],
    kal_odczytu=["00000", "11111", "01010", "10101"],  # read-out calibration circuits (pattern rotated per tile)
    seed_kolejnosc=20261004,         # random order of the measurement circuits (balance does not depend on order)
    # ---------------------------------------------------------------- DD
    dd="staggered XY4 (dynamical_decoupling.add_dd, bipartite colouring, windows >= 256 ns between two instructions)",
    # ---------------------------------------------------------------- analysis
    estymator=dict(
        k1="P(copy = 0000) per shot, read-out mitigated (per-qubit inverse assignment, per tile, from in-job "
           "calibration circuits)",
        k2="s * Z_anc * 1[copy 1 = 0000] per shot (s = +1 variant n, -1 variant f), read-out mitigated as k1; "
           "r = 1[copy 1 = 0000] (ancilla ignored) from the same shots",
        pooling="mean over all (circuit, tile) slots of a slot type (equal shots per slot), then mean over the 4 member "
                "types (k1) / 32 member-pair types = 16 pairs x 2 variants (k2) with equal weights = ensemble rho (x) rho",
        kalibracja="k1: affine y = f1 v + b1, OLS over chi1, chi2, chi3 (v = 5/6, 1/6, 0); m1 = (y_ens - b1)/f1. "
                   "k2: y = f2 v + g2 r (no intercept), OLS over the 16 reference types (9 pairs of chi1..chi3 used, "
                   "both variants; v = Re<ab|x><x|y><y|ab> in {5/6, 1/6, 0}), r = measured population of the same type; "
                   "m2 = (y_ens - g2 r_ens)/f2. The g2 r term removes the population-proportional bias of Z_anc "
                   "(ancilla relaxation towards |0>), which in the Aer model is ~0.02 r and would otherwise bias F by "
                   "-0.06 (affine-in-v model) -- see README",
        F="F_hat(a,b) = 1 - m1_hat^2 / m2_hat (equal-spectrum promise of rho_ico: 4 eigenvalues 1/4)",
    ),
    bootstrap=dict(B=2000, seed=777, rodzaj="multinomial resampling of every (circuit, tile) histogram, including the "
                   "read-out calibration circuits (primary); two-stage (tiles within tile class, then shots) reported"),
    regula=dict(
        N1="consistent with zero: |F0_hat| <= 2 sd_boot (sd_boot = primary shot bootstrap)",
        N2="bounded well below 1/9: U95 = F0_hat + 1.645 sd_boot <= 1/12 (= 0.75 x 1/9)",
        PASS="N1 and N2 -> 'no calibration artefact at the level of the null control'; report Delta below",
        Delta="Delta = F_ico_hat - F0_hat, sd_Delta = sqrt(sd_ico^2 + sd0^2) (independent jobs), z_Delta = Delta/sd_Delta; "
              "also with the two-stage (tile) bootstrap sd of both jobs",
        wyniki_negatywne="N1 fails with F0_hat > 2 sd: positive artefact -> the rho_ico claim is replaced by Delta / z_Delta; "
                         "N1 fails with F0_hat < -2 sd: negative bias (e.g. contrast transfer), rho_ico likely "
                         "underestimated, Delta reported; N1 holds but N2 fails: inconclusive (precision too low)",
        kontrole="as in the rho_ico job: (i) leave-one-out reference closure k = 1, 2; (ii) calibrated mean of the 12 "
                 "off-diagonal member pairs (ideal 0) and of the 4 diagonal pairs (ideal mean 1/4); (iii) m1 from the "
                 "2-copy circuits vs 1-copy; (iv) f_k, b1, g2, 3-parameter fit; per-variant n / f; (v) jackknife over "
                 "9-tiles; (vi) two-stage bootstrap; also z_delta bands as in the rho_ico job",
        NIE="The null control does not certify anything about entanglement; it tests only whether the protocol + "
            "calibration chain produces a spurious positive F on a target with F = 0 under the same hardware conditions. "
            "It is a different job (different time) than the rho_ico job; drifts between the jobs are not controlled.",
    ),
    ico=dict(job="db12j6p4b8bs73aaofa0", plan_hash="7d80796d56dbbcac7dddeb9befb2a01c7d1b82119e57d9935157e1e613629327",
             F=0.12880804159708092, sd_boot=0.021404142353016846, sd_dwustopniowe=0.03416877966707369,
             sd_jackknife=0.02178130095465535),
    delta_pasmo=[0.0, 0.01, 0.02],
)
