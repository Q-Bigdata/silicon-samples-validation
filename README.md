# Silicon Samples Validation Across Seven Targets

Code, prompt templates, frozen analysis plan, aggregate result tables, and redacted model replies for *Matching survey means does not ensure accurate treatment effects, heterogeneity or response structure*.

## Repository layout

| Path | Contents |
|---|---|
| `code/analyze.py`, `ladder_lib.py`, `ladder_stats.py` | Data loading, coding rules, estimands, bootstrap, and statistical helpers |
| `code/run_ladder.py` | Primary estimands, bootstrap (`B = 500`), H1, skill, and robustness -> `out/` |
| `code/diagnostics_part1.py`, `code/diagnostics_part2.py` | Extended distributional, composition, psychometric, mediation, persona, forecast, and PPI diagnostics -> `out_diag1/`, `out_diag2/` |
| `code/make_figs.py`, `code/make_fig_ext.py`, `code/make_si_tables.py` | Figures 1--5, Figs. S1--S3, and SI Tables S1--S24 |
| `code/tests_regression.py`, `code/ext_numbers.py` | Headline regression checks and cross-developer summary readout |
| `data_prep/prepare_human_data.py` | Rebuilds analysis-ready human subsets from public source files |
| `instruments/` | Questionnaire templates, persona builders, framing stimuli, parser, and API sampling scripts (no keys stored) |
| `prereg/` | Internally frozen analysis plan and SHA-256 manifest |
| `results/` | Aggregate result tables for the main four-model study (`results/out*`) and five-model cross-developer extension (`results/ext/out*`) |
| `silicon_redacted/` | Model replies keyed by random persona identifiers with persona text and order seeds removed |

## Environment

Tested with Python 3.11+ (`requirements.txt` pins the reference versions: `numpy==2.5.3`, `scipy==1.18.1`, `pandas==3.0.5`, `matplotlib==3.11.2`).

```bash
pip install -r requirements.txt
```

## Reproducing figures, SI tables, and regression checks

From the repository root (offline, no API calls):

```bash
./run_all.sh --tables
```

Or step-by-step on any platform (including Windows):

```bash
cd results
python ../code/make_figs.py
python ../code/make_fig_ext.py . ext figs/fig5_cross_developer.pdf
LADDER_EXT_DIR=ext python ../code/make_si_tables.py si_tables
cd ..
python code/tests_regression.py
```

Outputs are written to `results/figs/` and `results/si_tables/`.

## Full end-to-end reproduction (controlled-access archive)

To protect the linkage between public survey records and generated responses, row-level human subsets, persona tables, full prompt job files (including `jobs/manifest.json`), raw model replies, the persona-sampling job builder (`build_jobs.py`), and the persona-key table are not posted publicly and are deposited separately under a data-use agreement. With those directories (`data/`, `jobs/`, `silicon/`, `silicon_ext/`) placed at the repository root, `./run_all.sh` executes the full pipeline offline (~25 minutes on 2 CPUs with single-threaded BLAS).

## Public human data sources

- General Social Survey (GSS) Cumulative File 1972--2024, Release 3a (NORC at the University of Chicago, https://gss.norc.org/).
- Many Labs 1 cleaned dataset (OSF `wx7ck`, https://doi.org/10.17605/OSF.IO/WX7CK).
- Brader, Valentino, and Suhay (2008) framing dataset distributed with the R package `mediation` (https://doi.org/10.18637/jss.v059.i05).

## License

Code is released under the MIT License (see `LICENSE`). Third-party human datasets remain governed by their original terms of use. Generated outputs are simulations conditioned on recorded attributes and must not be attributed to source respondents.
