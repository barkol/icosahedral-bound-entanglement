"""PLANNED parameters of the experiment and of its analysis (all of them enter the plan hash; plan.py --dry-run serialises PARAMS together with README.md (analysis plan part), data/probes.json, the template, the tiles and the circuits). Changing anything here after the dry-run changes the hash and --submit refuses."""

PARAMS = dict(
    # ---------------------------------------------------------------- budget
    budzet_kons_s=43.0,              # conservative QPU estimate of the whole job (293 us/shot + 45 ms/circuit) <= this
                                     # (= 58 s expected remaining - 15 s margin; the LIVE guard in --submit is separate)
    shots_krok=50,                   # shots per circuit rounded down to a multiple of this
    # ---------------------------------------------------------------- probes and slot types
    sondy=["P0"],                    # P0 = (a*, b*) minimiser (F = 1/9). The control probe P1 (F = 1/2, in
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
        S1="protocol resolves F(a*,b*) > 0: z = F_hat/sd_boot >= 5 (statistical); also reported z_delta = "
           "F_hat/sqrt(sd_boot^2 + ((1 - F_hat) delta)^2) for delta = 1 %, 2 %",
        S2="consistency with ideal: |F_hat - 1/9| <= 3 sqrt(sd_boot^2 + ((1 - 1/9) 0.02)^2)",
        kontrole="(i) leave-one-out reference closure for k = 2 and k = 1 (empirical calibration-model error); "
                 "(ii) calibrated mean of the 12 off-diagonal member pairs (ideal 0) and of the 4 diagonal pairs; "
                 "(iii) m1 from the 2-copy circuits (r calibrated affinely on the 2-copy references with "
                 "v = (q_x + q_y)/2) vs m1 from the 1-copy circuits; (iv) f_k, b1, g2; 3-parameter fit "
                 "y = f v + g r + b (intercept diagnostic); per-variant estimates n / f; "
                 "(v) jackknife over 9-tiles; (vi) two-stage bootstrap",
        NIE="NOT an entanglement certificate: a single probe gives only an upper bound on F(rho); the estimator "
            "assumes the equal-spectrum promise; 1 - m1^2/m2 minimised over probes is > 0 also for separable states "
            "(0.003-0.04); F(rho_lab) = 0 for the full-rank laboratory state. The certificate of entanglement of this "
            "state is the gap witness / CCNR result of job db0cks6p9f3c73dakfeg (the article), not this job.",
    ),
    delta_pasmo=[0.0, 0.01, 0.02],
)
