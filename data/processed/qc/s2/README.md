# Stored runs of the final pipeline (dev set and the one test evaluation)

Outputs of the development runs (08/12/2026, dev set only, no test row read) and of the one test evaluation
(`final_test/`). Each dev directory is **one run**:
`manifest.json` holds the run id, the configurations / settings, and the hashes of the code, data, split and look-up
tables, written before the fits and checked after them. The runs were made on the compute server; each manifest
records the hash of the code that ran it. The code in the repository builds identical feature matrices (checked for the
configurations A, B, B_own, S4, S2 on seed 0 / fold 0), and one control fit (config `S2`, seed 0, fold 0, with the
thread settings of the runs) reproduced the stored out-of-fold predictions of `ablation_decision`
(`docs/final_pipeline.md`, section 4). The OOF files and manifests needed by the validators and by
`notebooks/06_modeling.ipynb` are kept.

Validate (read-only): `python src/model/ablation_report.py --run data/processed/qc/s2/<run> --configs <names>`
(checks completeness, hashes, folds and OOF; `run_tune.py --mode choose` re-validates the tuning runs from their OOF).

| Directory | Run id | Code hash (runner) | What | Used here |
|---|---|---|---|---|
| `steps_compare/` | 20261208-061144 | 29e08409… | steps A, B and the model comparison (step-comparison configuration for A, B; baseline parameters for `M_*`) | A, B, `M_base`, `M_ols`, `M_ridge`, `M_dtree`, `M_rf`, `M_xgb`, `M_cat_te` |
| `ablation_decision/` | 20261208-034917 | cceadbd1… | steps C and D, step-comparison configuration | S4 (= step C), S2 (= step D, final pipeline) |
| `coords3/` | 20261208-133343 | fb9ec635… | B_own: step A + the listing's own coordinates (control of B) | B_own |
| `tune_screen/` | 20261208-075558 | e75c30b6… | local tuning around T0, settings T0-T9, seed 0 | all 10 settings |
| `tune_verify/` | 20261208-122113 | e75c30b6… | the 3 best + T0 on seeds 1, 2 | T0, T1, T3, T5 |
| `tune_candidates.json` | | | candidates selected from the screen (top 3 + T0) | |
| `tune_chosen.json` | | | the pre-declared rule applied: **T0 kept** | |
| `diag/` | | bd0412e0… | T0 refitted on the 5 training folds of seed 0 + permutation importance by feature group | all |
| `diag_analysis/` | | | final CV per seed, error breakdown, external overlap along the steps (no fit) | all |
| `spatial_residual_A/` | | | spatial correlation of the step-A residuals (`src/model_check/spatial_residual.py`, no fit) | all |

Rows of configurations that are **not part of the final pipeline** stay in some run files only because the run files are
kept unchanged (their OOF files are not kept, and they are not reported anywhere):

- `steps_compare/results.csv`, `folds.csv`, `summary.csv`: `M_lasso`, `M_hgb`, `M_lgbm`, `M_cat` (not part of the
  model comparison; the runner in the repository no longer offers them).
- `ablation_decision/results.csv`, `folds.csv`, `summary.csv`: B0-B3, S1, S3 (not part of the final pipeline; their
  code is not in the repository). Its manifest keeps the learner and parameters under `inputs`.
- `summary.csv` files were written into the run directories when the runs were made; they are not covered by the output
  hashes. `ablation_report.py` writes its summary only with `--out`.
- `diag/refit_folds.csv` has a `fraction` column (always 1.0); the code in the repository writes the same table without it.

The external tables were read on the server from a copy of the `data/processed/ext_*` files (same md5, recorded in the
manifests; some manifests record the server directory as `ext_noshift_20261208`). The manifests also list `ext_listings_coords.csv` among
the geo tables; the final pipeline does not read it, but it stays in `data/external/` because the validators compare these hashes with
the current files. `final_test/`: the one test evaluation (`src/model/run_holdout.py`, 08/12/2026, commit `5ac6aaa`): `manifest.json`
(hashes of code, configuration, data, split, external tables, every serving lookup file, model file md5),
`test_metrics.csv`, `test_breakdown.csv`, `test_segments.csv`, `test_predictions.csv`, then `test_subgroups.csv`
(`ext_overlap.py`) and `demo_eval.csv` (`predictor.py --demo-eval`). `leak_twins.csv`: near-copies (`leak_twins.py`).
`final_run_logs/`: preflight, launch scripts, environment (`run_env.json`), logs, SHA-256 of every output, browser
screenshots of the demo. The model file is `data/processed/model_final_s2.joblib` (see README).
