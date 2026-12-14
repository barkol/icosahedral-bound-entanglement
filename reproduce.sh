#!/usr/bin/env bash
# Reproduce the numbers and figures of the article from the deposited data.
#
#   bash reproduce.sh            quick path (about 25 min on a 24-thread workstation): integrity checks, the
#                                analyses of the three IBM Quantum jobs from the counts, the gap analysis,
#                                the entanglement bounds from the hardware data, and all figures from cached data
#   bash reproduce.sh full       quick path plus the longer recomputations (bootstraps from scratch, classifier with
#                                group-split cross-validation, symmetric-extension (DPS) bounds, numerical tests of the bounds,
#                                5-sigma window with 10 000 replicas, v* bootstrap); needs MOSEK for the DPS steps
#
# The script is resumable: every finished step is recorded in reproduce_out/done.txt and skipped on a restart;
# the long steps keep their own checkpoints. Every recomputed output is compared with its archived copy in data/ or
# figures/*/data/ (code/tools/compare_outputs.py); the results are collected in reproduce_out/comparisons.txt.
# Tolerances: relative 1e-9 by default; looser where an output contains the result of a numerical optimisation
# (supremum of the variance in the Bernstein bound, solver tolerances of DPS steps).
# Environment: environment.yml (conda env create -f environment.yml). Set PYTHON to use another interpreter.
set -uo pipefail
MODE=${1:-quick}
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"
PY=${PYTHON:-python}
NPROC=${NPROC:-$(nproc 2>/dev/null || echo 4)}
OUT="$ROOT/reproduce_out"
mkdir -p "$OUT/logs"
touch "$OUT/done.txt" "$OUT/comparisons.txt"
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1

step() {   # step NAME command...   (runs in a subshell, log in reproduce_out/logs/NAME.log)
  local name=$1; shift
  if grep -qx "$name" "$OUT/done.txt"; then echo "skip  $name (done)"; return 0; fi
  echo "run   $name"
  local t0=$(date +%s)
  ( set -e; "$@" ) > "$OUT/logs/$name.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then
    echo "$name $(( $(date +%s) - t0 )) s" >> "$OUT/times.txt"; echo "$name" >> "$OUT/done.txt"
    echo "done  $name ($(( $(date +%s) - t0 )) s)"
  else
    echo "FAIL  $name (log: reproduce_out/logs/$name.log)"; tail -n 15 "$OUT/logs/$name.log"; exit 1
  fi
}
cmpo() {   # cmpo ARCHIVED RECOMPUTED [options]: record PASS/FAIL, never abort
  "$PY" "$ROOT/code/tools/compare_outputs.py" "$@" | tee -a "$OUT/comparisons.txt" || true
  return 0
}
fresh() { rm -rf "$@"; }   # removes re-computable outputs from the code/ workspace (archived copies stay in data/)

H=data/hardware_ibm_aachen_db0cks6p9f3c73dakfeg
G=data/two_copy_gap
E2=$G/experiment_db12j6p4b8bs73aaofa0
N0=$G/null_control_db1477aboios73dt34b0

# ---------------------------------------------------------------- integrity and provenance
step 00_manifest bash -c 'command -v sha256sum >/dev/null && sha256sum --quiet -c MANIFEST.sha256 && echo "MANIFEST OK"'
step 01_workspace "$PY" code/prepare_workspace.py --force
step 04_design_table "$PY" code/design_table/check_design_table.py

# ---------------------------------------------------------------- single-copy experiment (job db0cks6p9f3c73dakfeg)
s05() {
  cd code/single_copy_experiment && fresh results/analysis_db0cks6p9f3c73dakfeg.json \
  && "$PY" analysis.py --wyniki results/db0cks6p9f3c73dakfeg.npz -B 1000 && cd "$ROOT" \
  && cmpo $H/analysis_db0cks6p9f3c73dakfeg.json code/single_copy_experiment/results/analysis_db0cks6p9f3c73dakfeg.json --rtol 1e-4 --atol 1e-8 --label single-copy-analysis
}
step 05_single_copy_analysis s05
s06() {
  cd code/single_copy_numbers && fresh be_numbers.json data/fig_be_experiment.npz cache && "$PY" be_numbers.py && cd "$ROOT" \
  && cmpo data/single_copy_numbers/be_numbers.json code/single_copy_numbers/be_numbers.json --rtol 1e-4 --atol 1e-8 --label single-copy-numbers \
  && cmpo figures/fig2_single_copy_experiment/data/fig_be_experiment.npz code/single_copy_numbers/data/fig_be_experiment.npz --label fig2-data
}
step 06_single_copy_numbers s06
s07() {
  cd code/single_copy_numbers && fresh additional.json && "$PY" additional.py && cd "$ROOT" \
  && cmpo data/single_copy_numbers/additional.json code/single_copy_numbers/additional.json --label single-copy-additional
}
step 07_single_copy_additional s07
s07b() {   # two-stage bootstrap with tile exclusions, leave-one-tile-out table (about 1 min)
  fresh code/single_copy_reanalysis/out && "$PY" code/single_copy_reanalysis/reanalysis.py 1000 \
  && cmpo data/single_copy_reanalysis/results.json code/single_copy_reanalysis/out/results.json --rtol 1e-6 --atol 1e-9 --label single-copy-reanalysis
}
step 07b_single_copy_reanalysis s07b
s07c() {   # purification experiment on ibm_kingston (self-contained; writes into a temporary copy of its data directory)
  T=$(mktemp -d) && cp data/hardware_ibm_kingston_purification/analysis.json "$T/" \
  && "$PY" code/purification_experiment/analyze.py 2000 \
  && cmpo "$T/analysis.json" data/hardware_ibm_kingston_purification/analysis.json --rtol 1e-6 --atol 1e-9 --label kingston-analysis
}
step 07c_kingston_analysis s07c
s07d() {   # twirl applied by gates on ibm_kingston (13 December 2026); writes into its data directory, compared with a copy
  T=$(mktemp -d) && cp data/hardware_ibm_kingston_twirl/analysis.json "$T/" \
  && "$PY" code/twirl_experiment/analyze_twirl.py 2000 \
  && cmpo "$T/analysis.json" data/hardware_ibm_kingston_twirl/analysis.json --rtol 1e-6 --atol 1e-9 --label kingston-twirl-analysis
}
step 07d_kingston_twirl_analysis s07d
s08() {
  cd code/gap_identity && "$PY" identity_M.py --force && cd "$ROOT" \
  && cmpo data/product_vector_gap_witness/gap_identity/identity_M.json code/gap_identity/identity_M.json --label gap-identity
}
step 08_gap_identity s08
s08b() {   # exact symmetry of rho_ico over Q(sqrt 5), equivalence with the chessboard state, calibration of the kingston tiles
  fresh code/theory_checks/out && "$PY" code/theory_checks/a5_exact.py > /dev/null && "$PY" code/theory_checks/chessboard_equivalence.py > /dev/null \
  && cmpo data/theory_checks/a5_exact.json code/theory_checks/out/a5_exact.json --label symmetry-exact \
  && cmpo data/theory_checks/chessboard_equivalence.json code/theory_checks/out/chessboard_equivalence.json --atol 1e-12 --label chessboard-equivalence \
  && T=$(mktemp -d) && cp data/hardware_ibm_kingston_purification/tiles_check.json "$T/" \
  && "$PY" code/purification_experiment/check_tiles.py > /dev/null \
  && cmpo "$T/tiles_check.json" data/hardware_ibm_kingston_purification/tiles_check.json --label kingston-tiles
}
step 08b_exact_checks s08b
s09() {   # quick: the stored bootstrap replicas (checkpoints) and the stored simulation S2 are reused
  cd code/gap_witness && fresh data/zero_cost.json && "$PY" zero_cost.py && cd "$ROOT" \
  && cmpo data/product_vector_gap_witness/gap_witness/zero_cost.json code/gap_witness/data/zero_cost.json --label gap-witness
}
step 09_gap_witness s09

# ---------------------------------------------------------------- two-copy measurement and null control
s10() {
  cd code/two_copy_experiment && fresh results/analysis_data_db12j6p4b8bs73aaofa0.json \
  && "$PY" analysis.py --wyniki results/db12j6p4b8bs73aaofa0.npz && cd "$ROOT" \
  && cmpo $E2/results/analysis_data_db12j6p4b8bs73aaofa0.json code/two_copy_experiment/results/analysis_data_db12j6p4b8bs73aaofa0.json --label two-copy-analysis
}
step 10_two_copy_analysis s10
s11() {
  cd code/null_control && fresh results/analysis_data_db1477aboios73dt34b0.json \
  && "$PY" analysis.py --wyniki results/db1477aboios73dt34b0.npz && cd "$ROOT" \
  && cmpo $N0/results/analysis_data_db1477aboios73dt34b0.json code/null_control/results/analysis_data_db1477aboios73dt34b0.json --label null-control-analysis
}
step 11_null_control_analysis s11
s12() {
  cd code/two_copy_numbers && "$PY" two_copy_numbers.py --force && "$PY" null_control_numbers.py --force && cd "$ROOT" \
  && cmpo $G/numbers/two_copy_numbers.json code/two_copy_numbers/two_copy_numbers.json --label two-copy-numbers \
  && cmpo $G/numbers/null_control_numbers.json code/two_copy_numbers/null_control_numbers.json --label null-control-numbers \
  && cmpo figures/extra_two_copy_gap/data/fig_F_aachen.npz code/two_copy_numbers/data/fig_F_aachen.npz --label two-copy-figure-data-a \
  && cmpo figures/extra_two_copy_gap/data/fig_F_zero.npz code/two_copy_numbers/data/fig_F_zero.npz --label two-copy-figure-data-b
}
step 12_two_copy_numbers s12
s13() {
  cd code/quantitative_bounds && fresh data/hardware.json && "$PY" hardware.py && cd "$ROOT" \
  && cmpo data/quantitative_bounds/hardware.json code/quantitative_bounds/data/hardware.json \
       --ignore '(?i)(time|utc|elapsed|version|date|path|^inner$|^dps2$)' --label bounds-from-hardware \
  && cmpo data/quantitative_bounds/hardware.json code/quantitative_bounds/data/hardware.json --rtol 5e-2 --atol 1e-6 \
       --ignore '(?i)(time|utc|elapsed|version|date|path|n_cols)' --label bounds-from-hardware-explicit-separable-approximations
}
step 13_bounds_from_hardware s13

# ---------------------------------------------------------------- figures (from cached data; recomputable caches compared)
s14() {
  T=$(mktemp -d)
  cp figures/extra_gap_bounds/data/fig_F_confidence.npz "$T/"
  rm figures/extra_gap_bounds/data/fig_F_confidence.npz
  (cd figures/extra_gap_bounds && "$PY" plot_fig_F_confidence.py)
  cmpo "$T/fig_F_confidence.npz" figures/extra_gap_bounds/data/fig_F_confidence.npz --label gap-bounds-figure-data
  cp figures/extra_marginal_noise/data/plot_fig_marginal_noise.npz "$T/"
  rm figures/extra_marginal_noise/data/plot_fig_marginal_noise.npz
  (cd figures/extra_marginal_noise && "$PY" plot_fig_marginal_noise.py)
  cmpo "$T/plot_fig_marginal_noise.npz" figures/extra_marginal_noise/data/plot_fig_marginal_noise.npz --label marginal-noise-figure-data
  (cd figures/extra_overview_3d && "$PY" overlay.py final 600)
  (cd figures/extra_spectral_channels && "$PY" plot_II_A.py)
  (cd figures/extra_gap_numerics && "$PY" fig_gap.py)
  if command -v gle >/dev/null; then
    (cd figures/fig1_geometry && "$PY" geometry_data.py && "$PY" plot_geometry.py)
    (cd figures/fig2_single_copy_experiment && "$PY" fig2_data.py && "$PY" plot_fig2.py)
    (cd figures/fig3_purified_state && "$PY" plot_fig3.py)
  else echo "GLE not found: figures 1-3 of the article were not redrawn"; fi
  (cd figures/extra_two_copy_gap && "$PY" plot_fig_F_aachen.py)
  (cd figures/docs_classification && "$PY" fig1_plot.py)
  for s in figS_gap figS_robust figS_sim figS_states figS_tests; do (cd figures/docs_supplementary && "$PY" $s.py); done
  for f in extra_overview_3d/extra_overview_3d extra_spectral_channels/extra_spectral_channels extra_gap_numerics/extra_gap_numerics \
           extra_marginal_noise/extra_marginal_noise fig1_geometry/fig1_geometry fig2_single_copy_experiment/fig2_single_copy_experiment fig3_purified_state/fig3_purified_state \
           extra_two_copy_gap/extra_two_copy_gap extra_gap_bounds/extra_gap_bounds docs_classification/fig_be_classification \
           docs_supplementary/figS_gap docs_supplementary/figS_robust docs_supplementary/figS_sim docs_supplementary/figS_states \
           docs_supplementary/figS_tests; do
    test -s "figures/$f.pdf" && echo "figure written: figures/$f.pdf"
  done
}
step 14_figures s14

if [ "$MODE" != "full" ]; then
  echo; echo "quick path finished; comparisons:"; grep -c "^PASS" "$OUT/comparisons.txt" | sed 's/^/  PASS lines: /'
  grep "^FAIL" "$OUT/comparisons.txt" || echo "  no FAIL"
  exit 0
fi

# ---------------------------------------------------------------- full path (long recomputations)
s20() {   # bootstrap replicas and the simulation S2 of the gap analysis from scratch (~30 min)
  cd code/gap_witness && fresh data/zero_cost.json data/zc_boot_data_strz.npz data/zc_boot_data_2st.npz data/zc_S2.json \
  && "$PY" zero_cost.py && cd "$ROOT" \
  && cmpo data/product_vector_gap_witness/gap_witness/zero_cost.json code/gap_witness/data/zero_cost.json --label gap-witness-from-scratch
}
step 20_gap_witness_from_scratch s20
s21() {   # gap of rho_ico, level-2 symmetric-extension bound, chessboard grid (MOSEK; resumable)
  cd code/gap_witness && fresh data/theory_F.json && "$PY" theory_F.py --force && cd "$ROOT" \
  && cmpo data/product_vector_gap_witness/gap_witness/theory_F.json code/gap_witness/data/theory_F.json --rtol 1e-6 --atol 1e-8 --label gap-theory
}
step 21_gap_theory s21
s22() {   # classifier: random forest and Lasso with group-split cross-validation (~10 min on 4 cores)
  cd code/classifier_numbers/group_split && mkdir -p "$OUT/archived_group_split" && cp -p *.json *.npz *.pkl "$OUT/archived_group_split/" 2>/dev/null; \
  fresh group_split.json fig1g_statistics.json fig1g_quality.json fig1g_data.npz fig1g_models.pkl \
  && "$PY" group_split.py && cd "$ROOT" \
  && for f in group_split.json fig1g_statistics.json fig1g_quality.json fig1g_data.npz; do \
       cmpo "$OUT/archived_group_split/$f" code/classifier_numbers/group_split/$f --label classifier-$f; done
}
step 22_classifier_group_split s22
s23() {   # numerical tests of the entanglement bounds (column generation, DPS-2; resumable parts, multiprocessing)
  cd code/quantitative_bounds && mkdir -p "$OUT/archived_bounds" && cp -rp data/parts data/parts_near data/summary.json "$OUT/archived_bounds/" \
  && fresh data/parts data/summary.json && "$PY" verification.py --workers "$NPROC" && "$PY" tables.py && cd "$ROOT" \
  && cmpo "$OUT/archived_bounds/summary.json" code/quantitative_bounds/data/summary.json \
       --ignore '(?i)(min_margin|ratio_)' --label bounds-tests-no-violation \
  && cmpo "$OUT/archived_bounds/summary.json" code/quantitative_bounds/data/summary.json --rtol 0.3 --atol 1e-3 \
       --label bounds-tests-margins-of-explicit-separable-states
}
step 23_bounds_tests s23
s24() {   # 5-sigma window of p with B = 10000 two-stage replicas (resumable chunks; long)
  fresh code/single_copy_window/out/window_B10000.json code/single_copy_window/out/ckpt_window && "$PY" code/single_copy_window/window_5sigma.py \
  && cmpo data/single_copy_window/window_B10000.json code/single_copy_window/out/window_B10000.json --rtol 1e-6 --atol 1e-9 --label window-5sigma
}
step 24_window_5sigma s24
s25() {   # visibility threshold v* and its bootstrap error (MOSEK; resumable chunks)
  fresh code/single_copy_window/out/vstar_bootstrap.json code/single_copy_window/out/replicas_rho9.npz code/single_copy_window/out/ckpt_vstar \
  && "$PY" code/single_copy_window/vstar_bootstrap.py \
  && cmpo data/single_copy_window/vstar_bootstrap.json code/single_copy_window/out/vstar_bootstrap.json --rtol 1e-4 --atol 1e-6 --label vstar-bootstrap
}
step 25_vstar_bootstrap s25
s26() {   # marginal-noise Horodecki states: bosonic and swap-invariant level-2 extensions (MOSEK)
  fresh code/marginal_noise_extension/out && "$PY" code/marginal_noise_extension/extension_variants.py \
  && cmpo data/marginal_noise_extension/results_extension_variants.json code/marginal_noise_extension/out/results_extension_variants.json \
       --rtol 1e-3 --atol 1e-5 --ignore '(?i)(sec|status)' --label marginal-noise-extension-variants
}
step 26_marginal_noise_extension s26
echo; echo "full path finished"; grep "^FAIL" "$OUT/comparisons.txt" || echo "no FAIL"
