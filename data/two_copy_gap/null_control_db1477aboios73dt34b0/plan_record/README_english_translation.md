# English translation of the analysis plan: null control of the two-copy gap protocol on ibm_aachen

**This is a translation** of the analysis plan (section 1 of the description of the experiment), made for this repository.
The Polish original is not deposited. File and module names in the text are those of the
original working directory (for example `analiza.py` = `code/null_control/analysis.py`, `cel_zerowy.py` =
`target_null.py`, `dane/` = `data/`). Translation prepared for this repository.

---

# Null control of the F gap protocol (article II) on ibm_aachen: plan and analysis plan (04.10.2026)

**Nothing was sent.** KB sends (section 7). The only IBM calls: reading `target`/`properties` and `service.usage()` on account `ibm-account` (`odswiez.py`). The directory `protokol_F_aachen_20261004` was only read (SHA-256 sums of its files in `dane/zrodlo_protokol_F_sha256.txt`).

## 1. Analysis plan

This part of the README (up to the marker at the end of the section) is covered by the plan hash together with `parametry.py` (PARAMS), `analiza.py`, `cel_zerowy.py`, `dane/sondy.json`, `dane/zespol_zerowy.npz`, `dane/szablon.json`, `dane/kafelki.json`, the circuits, and the number of shots. Changing anything on this list after `--dry-run` results in a rejection of `--submit`.

**Goal.** Reviewer’s claim: positive F̂ = 0,129 ± 0,021 (z = 6,0, job db12j6p4b8bs73aaofa0, ideal 1/9) could be a calibration artifact (a 2 % error in f₂ already gives only 4,7σ). Null control: **the same** protocol, calibration model (y = f₂v + g₂r, ancilli n/f variants), circuit skeleton, template, tiles, DD and multiplexing, but the target state has a range spanned by product vectors, so **F = 0 exactly**.

**Null state** (`cel_zerowy.py`, `wybor_katow.py`).  
ρ₀ = Π_R/4, R = span{a*, a′} ⊗ span{b*, b′}:

- (a*, b*) is **exactly the probe of job ρ_ico**. Therefore the probe rotation, the entire core (H, 4 × CSWAP, H, probe, measurement) and reference states χ₁, χ₂, χ₃ are identical to job ρ_ico. Only the 4 ensemble members change.
- dim R = 4 = dim range of ρ_ico. R is spanned by 4 products {a*, a′} × {b*, b′}, so ρ₀ = (Π_A/2) ⊗ (Π_B/2) is separable (product), has the same spectrum 4 × 1/4 (the equal-estimator-spectrum promise exactly satisfied) and F(ρ₀) = F(a*, b*) = 0. The minimization procedure from job ρ_ico (200 starts) yields min F = −6·10⁻¹⁴.
- Members are a real orthonormal basis R (everything real as in ρ_ico, so 2q syntheses have the same gate classes). Each member is **entangled** (Schmidt rank 2) and has Schmidt values of the ρ_ico member with the same index (0,9129/0,4082 and 0,9078/0,4195, agreement 10⁻⁵). Overlaps with the probe are (9/8)·p_i(ρ_ico) = (0,573; 0,102; 0,014; 0,310), i.e., 16 pairs have the same relative weights as in job ρ_ico. It is not a computational basis: the largest weight of the computational component of a member is 0,51.
- Ideal values: m₁ = 1/4, m₂ = 1/16, F = 0. For ρ_ico they were 2/9, 1/18, 1/9. Derivatives ∂F/∂m₁ = −8 and ∂F/∂m₂ = 16 are the same, so errors propagate identically.
- **Angles a′, b′.** They are set by the model rule `wybor_katow.py` (grid 8 × 8, criterion: smallest max(|F₀ aer|, |F₀ koher|) in the Aachen noise screening model). The choice is t_A = 3π/8, t_B = π/2. Rationale: the calibration chain load depends on the state (model y = f₂v + g₂r is accurate only for white noise). In the Aer model **every** grid point gives positive F₀ (screening: from +0,016 to +0,042, median +0,029). The first rule (most dispersed components) gave in full pipeline +0,040 (aer) and +0,046 (koher). We reveal this because it also concerns the interpretation of ρ_ico (section 5).

**Comparison with job ρ_ico** (`porownaj_z_ico.py`, `plan/porownanie_ico.json`):

- references and calibration readout circuits: 508/508 slots (circuit, tile) identical gate-to-gate;
- template core identical (hash) in both n/f variants;
- members: the same number of CZ in each slot (75–77 CZ per 2 copies, 9–10 per 1 copy), CZ/circuit 0–722 as in ρ_ico;
- the same tiles (9 × 9 + 4 × 4 qubits, rule below), the same design (72 + 4 circuits, same order, seed 20261004), the same XY4.

**Tiles** (`wybor_kafelkow.py`, rule set in advance). We take exactly the tiles of job ρ_ico if all pass the tiles9.py filters (CZ < 1 %, readout < 3 %, T1 > 80 µs, T2 > 50 µs) under current calibration. Otherwise we create a new MILP (kafelki9.step2, same template). At calibration 04.10 12:26 all pass (max CZ 0,7 %).

**Budget.** The account has 46 s remaining (read at 12:52 and 12:56). Conservative estimate is 293 µs/shots + 45 ms/circuit. Constraint: estimate + 15 s ≤ remaining, i.e., ≤ 31 s. We set 30 s, which gives **76 circuits × 1150 shots**, conservative estimate 29,0 s (required remaining ≥ 44,0 s). Job ρ_ico (76 × 1750) cost 38 s versus estimate 42,4 s, so we expect about 26 s. **No repeat measurement of ρ_ico in this job**: budget split would give σ ≈ 0,035 for both and the control would lose resolution.

**Estimator and bootstrap**: unchanged from `protokol_F_aachen_20261004` (`analiza.py` is a copy; only the function `decide` is changed). Mitigation of readout from the calibration circuits of the job, y = f₂v + g₂r (OLS after 16 reference types), F̂₀ = 1 − m̂₁²/m̂₂. Multinomial bootstrap over shots (B = 2000, seed 777) is the primary one. Two-stage and jackknife over tiles we report alongside.

**Decision rule (null control).** sd denotes sd_boot (primary).

- **N1 (agreement with zero):** |F̂₀| ≤ 2 sd.
- **N2 (upper bound clearly below 1/9):** U95 = F̂₀ + 1,645 sd ≤ 1/12 (= 0,75 · 1/9).
- **PASS ⇔ N1 ∧ N2.** Conclusion: “no calibration artifact at this control level.”
- **We always report Δ = F̂_ico − F̂₀**, sd_Δ = √(0,0214² + sd²) (independent jobs) and z_Δ. We also provide the two-stage bootstrap version for both jobs (ρ_ico: 0,0342).
- **Negative results** (predefined):

  - N1 does not hold and F̂₀ > 2 sd: positive artifact. We replace the statement about ρ_ico with Δ and z_Δ.
  - N1 does not hold and F̂₀ < −2 sd: negative bias, F_ico is likely underestimated. We report Δ.
  - N1 holds, N2 does not: result inconclusive (too low precision).

- **Controls (not conditions)**, as in job ρ_ico: leave-one-out closure of the references, average of off-diagonal pairs (ideal 0) and diagonal pairs (ideal 1/4), m₁ from 2 copies versus 1 copy, f_k, b₁, g₂, model with a free term, n/f variants, jackknife, z₀ with the band δ = 1 % / 2 %. We also report F̂₀ against the Aer model prediction (section 5).

- **What we do NOT claim.** The control says nothing about entanglement. It only tests whether the protocol + calibration chain yields a false positive F when the state has F = 0 on the same hardware. This is a different job (different time) than ρ_ico, so drifts between jobs are not controlled.

**DD and guards** as in `protokol_F_aachen_20261004` (staggered XY4, `check_pair`, no DD and twirling in the runtime environment). Job tags: `protF0-<hash10>`, `commit-<HEAD12>`, `kontrolaZerowaF`, `rho0_separowalny`, `ref-db12j6p4b8`, `ibm_aachen`.

<!-- END OF ANALYSIS PLAN -->
