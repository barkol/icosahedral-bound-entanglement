# Icosahedral symmetry and separability of a bound entangled two-qutrit family certified on a superconducting processor: data and code

Karol Bartkiewicz, Patrycja Tulewicz and Franco Nori

This repository contains the data, the analysis code, the figure code and two documents with extended derivations and
additional results for the article "Icosahedral symmetry and separability of a bound entangled two-qutrit family certified on a superconducting processor" (submitted).
The article reports the symmetry of the icosahedral state, the experiment on ibm_aachen and the experiment on ibm_kingston.
The documents in `docs/` contain further material that the article cites or does not use (spectral identities, the classifier
study, the range-overlap protocol, the two-copy experiment with its null control). Every number of the article and of the
documents that comes from hardware data or from a simulation can be recomputed from the files here;
`reproduce.sh` does this and compares each recomputed output with its archived copy.

Repository: https://github.com/barkol/icosahedral-bound-entanglement. The companion article "Partial-transpose moments as
spin-chirality correlators" has its own repository: https://github.com/barkol/pt-moments-chirality-correlators.
Licences: code (`*.py`, `*.sh`) under the MIT License (`LICENSE-CODE-MIT.txt`); data, figures and documents under
CC BY 4.0 (`LICENSE-DATA-CC-BY-4.0.txt`); see `LICENSE`. How to cite: `CITATION.cff`.

## 1. Quick start

```bash
conda env create -f environment.yml        # environment "realignment-gap" (Python 3.12, qiskit 2.4.1, cvxpy, MOSEK)
conda activate realignment-gap
bash reproduce.sh                          # quick path, about 25 min on a 24-thread workstation
bash reproduce.sh full                     # plus the longer recomputations (about 1 h 15 min in total; MOSEK)
```

`reproduce.sh` first copies the archived data into the working directories of the scripts
(`python code/prepare_workspace.py`), then removes each re-computable output from the working directory, recomputes
it and compares it with the archived copy (`code/tools/compare_outputs.py`). Results: `reproduce_out/comparisons.txt`
(one PASS/FAIL line per output), logs in `reproduce_out/logs/`, timings in `reproduce_out/times.txt`. The script is
resumable (finished steps are listed in `reproduce_out/done.txt`). `VERIFICATION.md` records a run from a fresh copy.

The symmetric-extension (DPS) steps call `cvxpy` with `solver="MOSEK"` (free academic licences:
https://www.mosek.com/products/academic-licenses/). The quick path needs no solver. The figures use LaTeX text
rendering (`text.usetex`), so a TeX installation with `type1cm`, `amsmath` and `dvipng` is needed. Figures 1-3 of the
article are drawn with GLE (https://glx.sourceforge.io); without GLE `reproduce.sh` skips them and reports it. No step contacts
IBM Quantum; submitting or retrieving jobs (`plan.py`, `code/single_copy_audit/a1_ibm_download.py`) needs an
IBM Quantum account and `qiskit-ibm-runtime`, and is not needed to check any result.

## 2. Layout

```
code/                 analysis code (MIT), one directory per module; each module reads its inputs from its own
                      directory (copied there from data/ by code/prepare_workspace.py) and writes its outputs there
  single_copy_experiment/   design, circuits, analysis and non-asymptotic bound of the single-copy experiment
  single_copy_numbers/      numbers and figure data of the single-copy experiment (corrected two-sided bound in lib/)
  single_copy_reanalysis/   two-stage bootstrap with tile exclusions and the leave-one-tile-out table (figure 2c,d)
  purification_experiment/  analysis of the purification experiment on ibm_kingston (self-contained)
  twirl_experiment/         analysis of the experiment with the twirl applied by gates on ibm_kingston (uses purification_experiment/)
  single_copy_audit/        independent audit of the single-copy experiment (a1-a8)
  target_state_design/      optimisation of the target state and feasibility study
  gap_identity/             identity between the realignment witness and the gap witness of the target state
  gap_witness/              product-vector gap of the target state and gap analysis of the single-copy data
  quantitative_bounds/      entanglement bounds from the gap and their numerical tests
  two_copy_experiment/      design, circuits and planned analysis of the two-copy measurement of the gap
  null_control/             the same for the null control with a separable target
  two_copy_numbers/         numbers and figure data of the two-copy measurement and of the null control
  dynamical_decoupling/     staggered XY4 sequences used by the circuits of the two-copy jobs
  classifier_dataset/       certified 3x3 classification set (symmetric-extension certificates) and experiments
  classifier_numbers/       classifier numbers, group-split cross-validation (group_split/)
  classifier_checks/        held-out Lasso check and chirality-correction check
  channel_map/              detection map of the spectral channels and feature importances
  theory_checks/, supporting_checks/, pyramid_states/   numerical checks of the spectral identities, of the gap,
                            of CCNR with local filters and of the marginal-noise families
  grobner-negativity-chirality/, grobner_negativity_chirality_common.py   state generators and quantum operations
  design_table/             design table of the single-copy job and its cross-check against circuits and counts
  tools/                    output comparison
  prepare_workspace.py, workspace_map.tsv
data/                 data (CC BY 4.0); only purification_experiment/analyze.py, check_tiles.py and twirl_experiment/analyze_twirl.py write here (their own outputs)
  hardware_ibm_kingston_purification/, hardware_ibm_kingston_twirl/   the two experiments on ibm_kingston (sections 4a and 4b)
  hardware_ibm_aachen_db0cks6p9f3c73dakfeg/   single-copy job: bit strings, counts, circuits, plan, calibration
  design_table/, experiment_design/, analysis_plan/, audit/, single_copy_numbers/
  product_vector_gap_witness/, quantitative_bounds/
  two_copy_gap/         two-copy job (experiment_db12j6p4b8bs73aaofa0/), null control (null_control_db1477aboios73dt34b0/),
                        numbers/ and provenance/ (timeline of commits, design-log values)
  classifier/, channel_map/, supporting_computations/, target_state_design/
  figure_tables/        numbers of the figures of the two documents in docs/ (CSV)
figures/              one directory per figure: plotting script, figures/<fig>/data/*.npz (cached data), output PDF;
                      figures/published/ holds the PDFs of the article
docs/                 extended_derivations.{tex,pdf}, additional_results.{tex,pdf}, their figures, build.sh
```

## 3. The three IBM Quantum jobs on ibm_aachen (156 qubits; the two jobs on ibm_kingston are described in section 4a)

| | single-copy experiment | two-copy measurement of the gap | null control |
|---|---|---|---|
| job | db0cks6p9f3c73dakfeg | db12j6p4b8bs73aaofa0 | db1477aboios73dt34b0 |
| created (UTC) | 2026-10-03 09:27:12 | 2026-10-04 10:25:31 | 2026-10-04 12:16:30 |
| circuits x shots | 208 x 3100 | 76 x 1750 | 76 x 1150 |
| processor time | 171 s | 38 s | 26 s |
| plan hash (SHA-256, prefix) | 1616c9512b91 | 7d80796d56db | 96f6d2e61c0f |
| data | `data/hardware_ibm_aachen_db0cks6p9f3c73dakfeg/` | `data/two_copy_gap/experiment_db12j6p4b8bs73aaofa0/` | `data/two_copy_gap/null_control_db1477aboios73dt34b0/` |

IBM Quantum job results can be retrieved only by members of the submitting instance, so the files here are the data of
The name of the saved IBM Quantum account is replaced in the code and in the plan files by the placeholder `ibm-account`.
record. For each job the repository contains the bit strings and the counts, the transpiled circuits exactly as
submitted (QPY), the plan, the calibration snapshot of the device taken before submission and the submission record.
The analysis plans of the three jobs are deposited as English translations (`data/analysis_plan/`, `.../plan_record/`) together
with the JSON plan records, whose field names are abbreviations of Polish words. The scripts in `code/` are the programs
that were run, with comments, messages and file names translated to English.

## 4. Article item -> command -> output

Commands are run from the repository root after `python code/prepare_workspace.py`; `reproduce.sh` contains each of
them. "Archived" is the copy against which the recomputed file is compared.

### Single-copy experiment on ibm_aachen (figure 2, section "Certification on ibm_aachen", Methods)

| article item | command | output (archived copy) |
|---|---|---|
| W = 1.0211, λ = 0.0120, σ_W = 0.0008, σ_λ = 0.0005, 27.7σ and 25.2σ (shot bootstrap, B = 1000); two-stage bootstrap 7.6σ and 5.2σ; MLE W = 1.0204, λ = 0.0124; projection keeps 99.2% of the weight; slot fidelities 0.82-0.98; decision of the rule | `cd code/single_copy_experiment && python analysis.py --wyniki results/db0cks6p9f3c73dakfeg.npz -B 1000` | `results/analysis_db0cks6p9f3c73dakfeg.json` (`data/hardware_ibm_aachen_db0cks6p9f3c73dakfeg/analysis_db0cks6p9f3c73dakfeg.json`) |
| W(p), λ(p) of figure 2a,b; window 0.06 ≤ p ≤ 0.16; not PPT for p ≤ 0.035; λ_min = -0.0011 (3.5σ) without the code projection; W = 0.9969 (5.2σ) and λ = 0.0152 without readout mitigation; readout rescaled by 0.8/1.2/1.5 (figure 2c, > 19σ); qubit 127 (45% vs 2.7%); matrix-Bernstein bound λ ≥ 0.0014, Tr(Mρ̄) ≥ 1.0077 (corrected two-sided bound; the original implementation gave 0.0015); 5 CZ gates per state | `cd code/single_copy_numbers && python be_numbers.py` | `be_numbers.json`, `data/fig_be_experiment.npz` (`data/single_copy_numbers/`, `figures/fig2_single_copy_experiment/data/`) |
| crosstalk between tiles; gap of the ideal target | `cd code/single_copy_numbers && python additional.py` | `additional.json` (`data/single_copy_numbers/`) |
| design table and decoding of the bit strings | `python code/design_table/check_design_table.py` | exit code 0 (`data/design_table/design_table.csv`) |
| v* = 0.954 (level-2 symmetric extension of v ρ̂_c + (1-v) I/9) and the other audit checks | `cd code/single_copy_audit && python a3_reconstruction.py`, `a4_sensitivity.py`, `a5_dps_mle.py` (MOSEK), `a6_strict.py`, `a7_drift_crosstalk.py`, `a7b.py`, `a8_readout_correlation.py` | `data/*.json` (`data/audit/`) |
| two-stage bootstrap without the tile of qubit 127 and without the three tiles with the largest readout errors (figure 2c); witness from the six local projectors, 0.116 against 2/15; leave-one-tile-out table (figure 2d; W 1.0201-1.0231, λ 0.0114-0.0129) | `python code/single_copy_reanalysis/reanalysis.py` (about 3 min) | `out/results.json`, `out/leave_one_tile_out.csv` (`data/single_copy_reanalysis/`) |
| window 0.136 ≤ p ≤ 0.149 in which both conditions hold at 5σ of the two-stage bootstrap (B = 10 000, 20 chunks) | `python code/single_copy_window/window_5sigma.py` (long, resumable) | `out/window_B10000.json` (`data/single_copy_window/`) |
| v* = 0.954 with its bootstrap errors 0.0017 (shots) and 0.0050 (two-stage) | `python code/single_copy_window/vstar_bootstrap.py` (MOSEK, resumable) | `out/vstar_bootstrap.json` (`data/single_copy_window/`) |
| choice of N = 23 tiles and p = 0.14 from simulations | `cd code/single_copy_experiment && python choice_strict.py` | `data/choice_strict.json` (`data/experiment_design/`) |

### Product-vector-gap witness and entanglement bounds (sections "Product-vector gap and its witness", "Symmetry of the icosahedral state", Methods; documents)

| article item | command | output (archived copy) |
|---|---|---|
| M = 7/6 I - 3/2 P_K to 1.1e-15; W = 7/6 - 3ω/2; ω(0.14) = 0.0971; Bernstein bound ⇒ ω ≤ 0.1060 < 1/9 | `cd code/gap_identity && python identity_M.py --force` | `identity_M.json` (`data/product_vector_gap_witness/gap_identity/`) |
| ω = 0.0971, 27.7σ (shot bootstrap) and 7.6σ (two-stage) below 1/9; Hoeffding bound Tr(W_F Π ρ̄ Π) ≤ -0.0098; split-sample variant | `cd code/gap_witness && python zero_cost.py` (reuses the stored bootstrap replicas; `reproduce.sh full` recomputes them, about 30 min) | `data/zero_cost.json` (`data/product_vector_gap_witness/gap_witness/`) |
| F(ρ_ico) = 1/9, level-2 DPS bound 0.1111111103, threshold p < 1/5 | `cd code/gap_witness && python theory_F.py --force` (MOSEK, resumable) | `data/theory_F.json` |
| D ≥ 0.0098 at 5σ (0.0047 two-stage) and the other bounds of equations (3)-(5) at p = 0.14 (documents) | `cd code/quantitative_bounds && python hardware.py` | `data/hardware.json` (`data/quantitative_bounds/`) |
| numerical tests of the bounds (25 named, 108 random and 27 near-boundary states; documents, figure "Tests of the bounds") | `cd code/quantitative_bounds && python verification.py --workers 24 && python tables.py` (resumable parts in `data/parts/`) | `data/summary.json`, `data/parts/`, `data/parts_near/` |
| symmetry of ρ_ico in exact arithmetic over Q(√5): group of 60 elements, one h(g) for every g, exchange of the two classes of order 5, commutant of dimension 2; equivalence with the chessboard state (O_A, O_B of the Methods) | `python code/theory_checks/a5_exact.py`, `python code/theory_checks/chessboard_equivalence.py` | `out/a5_exact.json`, `out/chessboard_equivalence.json` (`data/theory_checks/`) |
| marginal-noise Horodecki states: thresholds of the bosonic and of the swap-invariant level-2 extension (Discussion) | `python code/marginal_noise_extension/extension_variants.py` (MOSEK) | `out/results_extension_variants.json` (`data/marginal_noise_extension/`) |
| icosahedral symmetry and the exact decomposition of the separable state at p = 1/5 | `python symmetry_A5.py`, `python exact_sympy.py` | `data/symmetry_A5.json`, `data/exact_sympy.json` |

### Two-copy measurement of the gap and null control (documents only; no result of the article depends on it)

| article item | command | output (archived copy) |
|---|---|---|
| F̂ = 0.1288, σ = 0.0214, z = 6.02; S2 tolerance 0.0835, deviation 0.0177; m̂_1 = 0.2183, m̂_2 = 0.0547, f_2 = 0.573; 5.57σ and 4.67σ with 1% and 2% transfer error; jackknife 5.9σ; two-stage 3.8σ | `cd code/two_copy_experiment && python analysis.py --wyniki results/db12j6p4b8bs73aaofa0.npz` | `results/analysis_data_db12j6p4b8bs73aaofa0.json` (`data/two_copy_gap/experiment_db12j6p4b8bs73aaofa0/results/`) |
| F̂_0 = 0.0102 ± 0.0288 (0.35σ), upper bound 0.0576, rule passes; Δ = 0.1186 ± 0.0359, 3.30σ (1.82σ two-stage) | `cd code/null_control && python analysis.py --wyniki results/db1477aboios73dt34b0.npz` | `results/analysis_data_db1477aboios73dt34b0.json` (`data/two_copy_gap/null_control_db1477aboios73dt34b0/results/`) |
| simulations before submission (0.116-0.118, bias +0.027 for ρ_0, +0.007 for ρ_ico, +0.016 to +0.042 for other null ranges), calibration variants (≤ 0.003), prediction 0.1109 ± 0.0011 from the single-copy data, 38 s and 26 s of processor time, times of the commits and the jobs; data of the figures `extra_two_copy_gap` and `extra_gap_bounds` | `cd code/two_copy_numbers && python two_copy_numbers.py --force && python null_control_numbers.py --force` | `two_copy_numbers.json`, `null_control_numbers.json` (`data/two_copy_gap/numbers/`), `data/fig_F_aachen.npz`, `data/fig_F_zero.npz` (`figures/extra_two_copy_gap/data/`) |
| Monte Carlo of the design (40 realizations per noise model) | `cd code/two_copy_experiment && python analysis.py --mc <model>` (similarly in `code/null_control`) | `sim/mc_*.json` |

### Spectral channels, product-vector gap and classifier (documents; the article quotes the marginal-noise thresholds and the filtered-realignment numbers in its Discussion)

| article item | command | output (archived copy) |
|---|---|---|
| random forest at zero false positives 58.9% (53.0-67.5% over five group splits), 80.7% at FPR ≤ 0.1%, per-family recall | `cd code/classifier_numbers/group_split && python group_split.py` (about 10 min on 4 cores) | `group_split.json`, `fig1g_*.json` (`data/classifier/classifier_numbers/group_split/`) |
| ‖R‖₁ statistics of the chessboard grids (77%, 81%, 22.8%, up to 1.062), other classifier numbers | `cd code/classifier_numbers && python numbers.py`, `python audit_numbers.py` (compute-if-missing caches) | `numbers.json`, `audit_numbers.json` |
| certified classification set (symmetric-extension labels) | `cd code/classifier_dataset && bash run.sh` (hours, MOSEK, resumable) | `dataset.npz`, `certificates.json`, `results/` (`data/classifier/classifier_dataset/`) |
| detection map of the channels and feature importances | `cd code/channel_map && python compute_map.py` (resumable), `python importance.py` | `map.json`, `importance.json` (`data/channel_map/`) |
| gap statistics of the chessboard states, κ(V) from 1.7e3 to 1.7e6 | `code/theory_checks/f_gap_F.py`, `g_vandermonde.py`; `code/supporting_checks/V1/v1_t8_hist.py`, `V2/v2b_thresholds_F.py` | `data/supporting_computations/` |
| marginal-noise thresholds t_cert = 0.016-0.068, 0.178/0.187; CCNR after the filter normal form and after an optimised filter | `code/pyramid_states/dps_mn.py`, `pyramid.py`; `code/supporting_checks/V3/window.py`, `V4/b5_fnf.py` | `data/supporting_computations/` |

### Figures

| figure | command (from the figure directory; reads only `data/`) | output |
|---|---|---|
| 1 (article) | `cd figures/fig1_geometry && python geometry_data.py && python plot_geometry.py` (GLE) | `fig1_geometry.pdf` |
| 2 (article) | `cd figures/fig2_single_copy_experiment && python fig2_data.py && python plot_fig2.py` (GLE) | `fig2_single_copy_experiment.pdf` |
| 3 (article) | `cd figures/fig3_purified_state && python plot_fig3.py` (GLE) | `fig3_purified_state.pdf` |
| figures of the documents | `figures/docs_classification/fig1_plot.py`, `figures/docs_supplementary/figS_*.py` | PDFs in the same directories (`docs/figures/`) |
| two-copy result and bounds on the gap (not in the article) | `cd figures/extra_two_copy_gap && python plot_fig_F_aachen.py`; `cd figures/extra_gap_bounds && python plot_fig_F_confidence.py` | `extra_two_copy_gap.pdf`, `extra_gap_bounds.pdf` |
| spectral channels, gap statistics, marginal noise, overview (not in the article) | `figures/extra_spectral_channels/plot_II_A.py`, `figures/extra_gap_numerics/fig_gap.py`, `figures/extra_marginal_noise/plot_fig_marginal_noise.py`, `figures/extra_overview_3d/overlay.py final 600` (rendered surfaces in `render/`, computed by `compute_graphic3d.py`, rendered by `blender_g3d.py` with Blender) | PDFs in the same directories |

Each plotting script loads only its cached data (`figures/<fig>/data/`); where a cache is missing it is computed
from the outputs of `code/` (compute-if-missing). `reproduce.sh` recomputes the caches of figure 2 and of the figures
`extra_marginal_noise`, `extra_two_copy_gap` and `extra_gap_bounds` and compares them with the archived ones.

## 4a. Purification experiment on ibm_kingston (figure 3, section "Purified state on ibm_kingston")

The processor prepares the mixed state itself: a pure state of six qubits on a line (qutrit A, two ancillas, qutrit B;
14 CZ gates) whose reduced state on the four system qubits is the icosahedral state in the code subspace.

| | stage 1 (delay scan) | stage 2 (tomography) |
|---|---|---|
| job | dcdenkvamn1s73aq1pk0 | dcdfj8om0k8s738l23d0 |
| date | 10 December 2026 | 10 December 2026 |
| circuits x shots | 53 x 500 | 85 x 10 000 |
| processor time | 9 s | 225 s |
| tiles | 9 lines of 6 qubits measured, 8 analysed (tile 6 is rejected as an outlier, see `tiles_excluded_from_analysis` in `design.json`) | the same |
| settings | 7 (sufficient for omega), 7 delays | 81 Pauli settings, delay 0 |

Data: `data/hardware_ibm_kingston_purification/` (`design.json` with tiles, settings, calibration patterns and the
description of every circuit; `stage*_counts.npz` with `K[circuit, tile, outcome]`; the transpiled circuits `stage*_circuits.qpy`;
the parameters of the preparation circuit `purification_ansatz_14cz.json`; the calibration snapshot of the device).

| numbers in the paper | command | output |
|---|---|---|
| omega = 0.0449 +- 0.0047 (14.2 sigma below 1/9; 63.3 sigma shot bootstrap); lambda = 0.0022 +- 0.0011 (2.1 sigma); lambda = -0.0023 without the projection; code weight 96.8%; weight 0.955 on the range, trace distance 0.028 from the family; tiles: lambda from -0.005 to 0.001; twirled state: lambda = omega/5 = 0.0090 +- 0.0009 (9.6 sigma), tiles 0.005 to 0.013; stage 1: omega = 0.068, 0.095, 0.144 at 0, 2.5, 5 microseconds; smallest eigenvalue of the estimate 0.0058 | `cd code/purification_experiment && python analyze.py` (about 2 min; bootstrap seeds fixed) | `data/hardware_ibm_kingston_purification/analysis.json`, `figures/fig3_purified_state/data/fig3.npz` |
| outlier tile 6 (not analysed) | set `"tiles_excluded_from_analysis": []` in `design.json` and run `analyze.py` (per-tile values under `stage2/tiles`) | not archived |
| tile thresholds of the Methods (readout 3%, T1 80 microseconds, T2 50 microseconds, CZ 1%), disjoint tiles | `python code/purification_experiment/check_tiles.py` | `data/hardware_ibm_kingston_purification/tiles_check.json` |
| figure "Purified state on ibm_kingston" (with the run of section 4b in panels b and c) | `cd figures/fig3_purified_state && python plot_fig3.py` (GLE) | `fig3_purified_state.pdf` |

Outcome index o = 0..15 of a tile: the bit of system qubit i (A high, A low, B high, B low) is `(o >> (3 - i)) & 1`.
`analyze.py` is self-contained (numpy only) and does not use the other modules of this repository.

## 4b. Twirl applied by gates on ibm_kingston (figure 3b,c, paragraph "Twirl on the processor")

The same preparation (14 CZ) is followed by the local operation D(g) on qutrit A and D'(g) on qutrit B, with g one of the
60 rotations of the icosahedron; 56 of the 60 operations need two CZ gates on each side, the other four none. In each of
the 81 settings every tile receives 20 elements and over the six tiles every element occurs exactly twice, so that the
average over the tiles is the exact twirl of the prepared states. The analysis sums the counts of all circuits that
measure the same setting on the same tile and applies no twirl.

| | stage A (pilot) | stage B (tomography) |
|---|---|---|
| jobs | dcf6d0torb1c738up7fg | dcf6efl97ukc738teprg, dcf6ej597ukc738teq00, dcf6elvamn1s73asfisg, dcf6eovamn1s73asfj00, dcf6ert97ukc738teq80 |
| date | 13 December 2026 | 13 December 2026 |
| circuits x shots | 84 + 4 calibration, 1000 shots | 5 x (324 + 4 calibration), 600 shots; 12 000 shots per setting and tile |
| processor time | 25 s | 5 x 55 s |
| tiles | 6 lines of 6 qubits (seven passed the thresholds of section 4a; six give an exact twirl) | the same |
| settings, group elements | 7 settings, 12 random elements | 81 Pauli settings, all 60 elements twice per setting |
| rule fixed before the run | tomography only if omega <= 0.08 | bound entanglement at 5 sigma if both z-scores (two-stage) are >= 5 |

Data: `data/hardware_ibm_kingston_twirl/` (`design.json` with the tiles, the 60 pairs of matrices D(g), D'(g) and their CZ
counts, the settings, the calibration patterns and the description of every circuit, including the group element of every
tile; `stage*_counts.npz` with `K[circuit, tile, outcome]`; the calibration snapshot of the device, retrieved before the
run (field `pobrano` = time of retrieval); the SHA-256 of the transpiled circuits of every job in `design.json`).
The transpiled circuits themselves are in `circuits_qpy_20261213.tar.gz` (QPY format version 17, readable with qiskit 2.4.1
from `environment.yml` and later; `plan/A.qpy`, `plan/B0.qpy` .. `plan/B4.qpy` and the plan `plan/plan.json`, whose field
names are in Polish). `python code/twirl_experiment/check_circuits.py` (about 1 min) checks that their SHA-256 and their
number agree with the jobs in `design.json` and with the counts.

| numbers in the paper | command | output |
|---|---|---|
| pilot omega = 0.050 +- 0.006; omega = 0.0535 +- 0.0054 (10.7 sigma below 1/9; 47.6 sigma shot bootstrap); lambda = 0.0065 +- 0.0014 (4.6 sigma; 9.7 sigma shot bootstrap); lambda = -0.0002 without the projection; code weight 96.6%; omega/5 = 0.0107; every group element twice per setting | `python code/twirl_experiment/analyze_twirl.py` (about 1 min) | `data/hardware_ibm_kingston_twirl/analysis.json`, `figures/fig3_purified_state/data/fig3_twirl.npz` |

The five-sigma rule is not met for lambda (4.6 sigma), so the paper states the two significances separately.

## 5. Conventions of the single-copy job

Tile t is the physical path (a1, a0, b0, b1); logical qubits 0..3 are the physical qubits [a0, a1, b0, b1]; qutrit A =
logical (0, 1), qutrit B = logical (2, 3); level a = bit0 + 2 bit1; the 16-dimensional index is x = a + 4b. Logical
qubit k of tile t is measured into classical bit 4t + k. The bit strings (`db0cks6p9f3c73dakfeg_bitstrings.npz`, keys
`c000`..`c207`, arrays (3100, 12) uint8) are qiskit `BitArray.array` (classical bit i is bit i mod 8 of byte 11 - i//8).
The counts `K[c, t, x]` (208 x 23 x 16) give the outcomes of tile t in circuit c. States 0..3 are the four members of
the equal-weight ensemble of the target state, states 4..12 the code states |a, b> with state - 4 = 3a + b. Settings:
one Pauli letter per logical qubit q0 q1 q2 q3 (81 settings; the seven settings of the realignment witness repeated
three more times in a sequence of 102). `data/design_table/design_table.csv` lists state, setting and qubits for each
(circuit, tile).

## 6. Notes

* Field names in the JSON records and outputs, some variable names and the command-line options of the analysis
  scripts (for example `--wyniki` = results file, `--sym` = simulated scenario) are abbreviations of Polish words.
  They are kept unchanged because the plan records and the archived outputs use them.
* Not included: the three random-forest models of `classifier_dataset/results/model_*.pkl` (47 MB; regenerated by
  `e3_experiments.py`, seed 42); the bootstrap caches of `be_numbers.py` (regenerated in a few minutes); large
  intermediate files of the design simulations (`sim/probs_*`, Monte Carlo checkpoints); run logs.
* The two documents in `docs/` are compiled by `bash docs/build.sh` (pdflatex).

## 7. Integrity

`MANIFEST.sha256` lists the SHA-256 of every file: `sha256sum -c MANIFEST.sha256`.
