# Verification

Run of `bash reproduce.sh full` (the quick path followed by the long steps) on a fresh copy of this repository, unpacked from a
tar archive of the tree, on a Linux workstation (2 x Intel Xeon X5690, 3.47 GHz, 24 hardware threads, 94 GB RAM), 10-11 December 2026.
Environment: conda environment created from `environment.yml`: Python 3.12.16, numpy 2.3.5, scipy 1.17.1, scikit-learn 1.8.0,
qiskit 2.4.1, qiskit-aer 0.17.2, cvxpy 1.8.2, MOSEK 11.1.11, matplotlib 3.10.9. The script finished with exit code 0.

Wall time: quick path (steps 00-14) 30 min 20 s; full path (all steps) 136 min 34 s.

## Steps

| step | what | wall time | result |
|---|---|---|---|
| `00_manifest` | SHA-256 of every file against MANIFEST.sha256 | 0 min 1 s | done (exit code 0) |
| `01_workspace` | copy of the data into the working directories | 0 min 1 s | done (exit code 0) |
| `04_design_table` | design table vs plan, transpiled circuits, exact tile simulation, counts from bit strings | 0 min 23 s | done (exit code 0) |
| `05_single_copy_analysis` | analysis of the ibm_aachen single-copy job from the counts (B = 1000) | 14 min 6 s | done (exit code 0) |
| `06_single_copy_numbers` | numbers and figure data of the single-copy section (bootstraps recomputed) | 4 min 14 s | done (exit code 0) |
| `07_single_copy_additional` | crosstalk between tiles, gap of the ideal target | 0 min 10 s | done (exit code 0) |
| `07b_single_copy_reanalysis` | reanalysis of the single-copy job (robustness variants) | 3 min 16 s | done (exit code 0) |
| `07c_kingston_analysis` | analysis of the ibm_kingston purification job from the counts (eight tiles) | 3 min 50 s | done (exit code 0) |
| `08_gap_identity` | identity M = 7/6 I - 3/2 P_K and omega(0.14) | 0 min 2 s | done (exit code 0) |
| `08b_exact_checks` | exact icosahedral-group checks, chessboard equivalence, tile selection check | 1 min 13 s | done (exit code 0) |
| `09_gap_witness` | gap analysis from stored bootstrap replicas | 0 min 17 s | done (exit code 0) |
| `10_two_copy_analysis` | analysis of the two-copy job from the counts | 0 min 16 s | done (exit code 0) |
| `11_null_control_analysis` | analysis of the null control from the counts | 0 min 15 s | done (exit code 0) |
| `12_two_copy_numbers` | numbers and figure data of the two-copy experiment | 0 min 1 s | done (exit code 0) |
| `13_bounds_from_hardware` | entanglement bounds from the hardware data | 1 min 47 s | done (exit code 0) |
| `14_figures` | figures from cached data; two caches recomputed | 0 min 28 s | done (exit code 0) |
| `20_gap_witness_from_scratch` | gap analysis with bootstrap replicas and simulation recomputed | 12 min 12 s | done (exit code 0) |
| `21_gap_theory` | gap of the target, level-2 DPS bound, chessboard grid (MOSEK) | 0 min 23 s | done (exit code 0) |
| `22_classifier_group_split` | classifier with group-split cross-validation | 13 min 59 s | done (exit code 0) |
| `23_bounds_tests` | numerical tests of the entanglement bounds | 25 min 4 s | done (exit code 0) |
| `24_window_5sigma` | 5-sigma window of p, two-stage bootstrap with B = 10 000 | 13 min 2 s | done (exit code 0) |
| `25_vstar_bootstrap` | bootstrap of v* (level-2 PPT symmetric extension, MOSEK) | 38 min 37 s | done (exit code 0) |
| `26_marginal_noise_extension` | marginal-noise extension variants | 2 min 57 s | done (exit code 0) |

## Comparisons of recomputed outputs with the archived copies

Tolerances: relative 1e-9 and absolute 1e-12 unless stated in `reproduce.sh`; text values (notes, messages) are
compared separately and listed as differing text values.

```
PASS single-copy-analysis: 0 differences beyond rtol 0.0001/atol 1e-08; max relative difference 1.3e-05; 2 text values differ
PASS single-copy-numbers: 0 differences beyond rtol 0.0001/atol 1e-08; max relative difference 1.3e-05
PASS fig2-data: 0 differences beyond rtol 1e-09/atol 1e-12; max relative difference 2.3e-13
PASS single-copy-additional: 0 differences beyond rtol 1e-09/atol 1e-12; max relative difference 5.7e-15
PASS single-copy-reanalysis: 0 differences beyond rtol 1e-06/atol 1e-09; max relative difference 6.7e-01
PASS kingston-analysis: 0 differences beyond rtol 1e-06/atol 1e-09; max relative difference 3.7e-13
PASS gap-identity: 0 differences beyond rtol 1e-09/atol 1e-12; max relative difference 2.0e-01
PASS symmetry-exact: 0 differences beyond rtol 1e-09/atol 1e-12; max relative difference 0.0e+00
PASS chessboard-equivalence: 0 differences beyond rtol 1e-09/atol 1e-12; max relative difference 1.7e-16
PASS kingston-tiles: 0 differences beyond rtol 1e-09/atol 1e-12; max relative difference 0.0e+00
PASS gap-witness: 0 differences beyond rtol 1e-09/atol 1e-12; max relative difference 1.4e-07
PASS two-copy-analysis: 0 differences beyond rtol 1e-09/atol 1e-12; max relative difference 4.2e-13; 2 text values differ
PASS null-control-analysis: 0 differences beyond rtol 1e-09/atol 1e-12; max relative difference 6.6e-14; 2 text values differ
PASS two-copy-numbers: 0 differences beyond rtol 1e-09/atol 1e-12; max relative difference 4.2e-13
PASS null-control-numbers: 0 differences beyond rtol 1e-09/atol 1e-12; max relative difference 6.6e-14
PASS two-copy-figure-data-a: 0 differences beyond rtol 1e-09/atol 1e-12; max relative difference 1.7e-14
PASS two-copy-figure-data-b: 0 differences beyond rtol 1e-09/atol 1e-12; max relative difference 6.6e-14
PASS bounds-from-hardware: 0 differences beyond rtol 1e-09/atol 1e-12; max relative difference 2.1e-13; 3 text values differ
PASS bounds-from-hardware-explicit-separable-approximations: 0 differences beyond rtol 0.05/atol 1e-06; max relative difference 2.5e-02; 3 text values differ
PASS gap-bounds-figure-data: 0 differences beyond rtol 1e-09/atol 1e-12; max relative difference 2.3e-14
PASS marginal-noise-figure-data: 0 differences beyond rtol 1e-09/atol 1e-12; max relative difference 0.0e+00
PASS gap-witness-from-scratch: 0 differences beyond rtol 1e-09/atol 1e-12; max relative difference 1.4e-07
PASS gap-theory: 0 differences beyond rtol 1e-06/atol 1e-08; max relative difference 1.9e+00; 1 text values differ
PASS classifier-group_split.json: 0 differences beyond rtol 1e-09/atol 1e-12; max relative difference 6.0e-14
PASS classifier-fig1g_statistics.json: 0 differences beyond rtol 1e-09/atol 1e-12; max relative difference 4.5e-16
PASS classifier-fig1g_quality.json: 0 differences beyond rtol 1e-09/atol 1e-12; max relative difference 0.0e+00
PASS classifier-fig1g_data.npz: 0 differences beyond rtol 1e-09/atol 1e-12; max relative difference 1.9e-12
PASS bounds-tests-no-violation: 0 differences beyond rtol 1e-09/atol 1e-12; max relative difference 0.0e+00
PASS bounds-tests-margins-of-explicit-separable-states: 0 differences beyond rtol 0.3/atol 0.001; max relative difference 2.6e-01
FAIL window-5sigma: 60 differences beyond rtol 1e-06/atol 1e-09; max relative difference 1.9e-01
FAIL vstar-bootstrap: 6 differences beyond rtol 0.0001/atol 1e-06; max relative difference 9.7e-02
PASS marginal-noise-extension-variants: 0 differences beyond rtol 0.001/atol 1e-05; max relative difference 0.0e+00
```

30 comparisons PASS, 2 FAIL.

## The two failed comparisons

`window-5sigma` and `vstar-bootstrap` are bootstrap computations. Their archived outputs had been produced by an earlier
version of the analysis library, which draws the random numbers in a different order, so the same seeds gave different replicas.
The differences are of the size of the bootstrap error itself:

| quantity | archived before this run | this run |
|---|---|---|
| window of p with both conditions at 5 sigma | 0.136 to 0.149 (14 grid points) | 0.136 to 0.149 (14 grid points) |
| witness at p = 0.14, B = 10 000 | 7.61 sigma | 7.56 sigma |
| PPT condition at p = 0.14, B = 10 000 | 5.24 sigma | 5.29 sigma |
| v* of the data | 0.954176 | 0.954176 |
| standard deviation of v*, shot bootstrap | 0.00168 | 0.00171 |
| standard deviation of v*, two-stage bootstrap | 0.00449 | 0.00497 |

After this run the two archived files in `data/single_copy_window/` were replaced by the outputs of this run, and the value quoted
in the article and in `README.md` for the two-stage standard deviation of v* was changed from 0.0045 to 0.0050. No other quoted
number changes. The scripts in this repository are deterministic: the first three replicas of `window_5sigma.py` computed on a
second machine (numpy 2.2.2) agree with this run to all printed digits. A complete second run of steps 24 and 25 against the
replaced files was made on 11 December 2026 on the same machine, from a fresh copy of this repository: both comparisons pass,
`window-5sigma` with tolerances rtol 1e-06 and atol 1e-09 and `vstar-bootstrap` with rtol 1e-04 and atol 1e-06, in each case with
zero differences and a maximum relative difference of 0.

## Notes

* Tolerances. The single-copy analysis and its numbers contain a supremum of a variance found by numerical
  optimisation (second-order remainder of the matrix-Bernstein bound); it agrees with the archived value to a relative
  1.3e-5, so these two outputs are compared at relative 1e-4. The explicit separable approximations of
  `quantitative_bounds/hardware.py` and the margins in the numerical tests of the bounds come from column generation with
  random restarts and agree within 2.5% and 26%, respectively; they are upper bounds used only to show that no bound is
  violated. The quantities that matter there (number of states, violations, inconsistencies with the level-2 relaxation,
  detected states) are identical (`bounds-tests-no-violation`).
* The comparisons `single-copy-reanalysis`, `gap-identity` and `gap-theory` report a large maximal relative difference
  with zero differences beyond tolerance. The relative difference is large only for entries whose absolute difference is
  below the absolute tolerance.
* Text values: free-text fields of a few outputs were written by the scripts in English, while the archived outputs keep
  the original wording; they are counted as differing text values, not as failures.
* Figures. Step 14 redraws the matplotlib figures and recomputes two figure caches. `reproduce.sh` does not call GLE,
  so the figures drawn with GLE (`figures/*/*.gle`) were not redrawn in this run.
* After this run the following files were edited: `README.md` (wording, the value 0.0050), the free-text field
  `exclusion_reason` in `data/hardware_ibm_kingston_purification/design.json`, the two files in `data/single_copy_window/`
  described above, this file and `MANIFEST.sha256`. No code was changed.

## Addition of 14 December 2026: twirl applied by gates on ibm_kingston

Step `07d_kingston_twirl_analysis` (section 4b of README.md) was added after the run above. It was checked separately on a
fresh copy of the tree: `python code/twirl_experiment/analyze_twirl.py 2000` with the archived `analysis.json` and
`fig3_twirl.npz` removed (about 40 s); the recomputed `analysis.json` agrees with the archived one exactly (PASS, maximal relative
difference 0). The figure `fig3_purified_state.pdf` was redrawn from the cached data with `plot_fig3.py`.
