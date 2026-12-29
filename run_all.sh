#!/usr/bin/env bash
# Single offline entry point (no model calls). Usage:
#   ./run_all.sh            full pipeline (controlled-access archive: needs data/, jobs/, silicon/, silicon_ext/)
#   ./run_all.sh --tables   redraw figures and SI tables and run the regression tests from results/ (public archive)
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # avoids BLAS oversubscription in the bootstrap
NPROC=${NPROC:-$(python3 -c "import os; print(max(1, (os.cpu_count() or 2)))")}
if [[ "${1:-}" != "--tables" ]]; then
  for d in data jobs silicon; do [[ -d $d ]] || { echo "missing $d/ (controlled-access files); use --tables"; exit 1; }; done
  # main study: four Claude models
  python3 code/run_ladder.py full 500 "$NPROC"      # estimands, bootstrap (B = 500), H1, skill, robustness -> out/
  python3 code/diagnostics_part1.py                          # supplementary diagnostics (part 1) -> out_diag1/
  python3 code/diagnostics_part2.py                         # supplementary diagnostics (part 2) -> out_diag2/
  mkdir -p results && rm -rf results/out results/out_diag1 results/out_diag2 && cp -r out out_diag1 out_diag2 results/
  # cross-developer extension: five OpenAI and Google models, same code, separate run
  if [[ -d silicon_ext ]]; then
    rm -rf ext_run && mkdir ext_run
    for d in data jobs instruments code; do ln -s ../$d ext_run/$d; done; ln -s ../silicon_ext ext_run/silicon
    ( cd ext_run && LADDER_MODELS=ext python3 code/run_ladder.py full 500 "$NPROC" && LADDER_MODELS=ext python3 code/diagnostics_part1.py \
        && LADDER_MODELS=ext python3 code/diagnostics_part2.py )
    rm -rf results/ext && mkdir -p results/ext && cp -r ext_run/out ext_run/out_diag1 ext_run/out_diag2 results/ext/
  fi
fi
( cd results && python3 ../code/make_figs.py \
    && { [[ -d ext ]] && python3 ../code/make_fig_ext.py . ext figs/fig5_cross_developer.pdf || true; } \
    && LADDER_EXT_DIR=ext python3 ../code/make_si_tables.py si_tables )
python3 code/tests_regression.py
