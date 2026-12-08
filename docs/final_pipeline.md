# The final pipeline: method, selection on the development set and limitations

This note describes the final pipeline of the project and how each of its parts was chosen. Every number is on the
development set (dev, 22,327 listings, grouped cross-validation) unless it is marked as the held-out test set. The
configuration is [`config/s2.json`](../config/s2.json); the stored runs are described in
[`data/processed/qc/s2/README.md`](../data/processed/qc/s2/README.md); all result tables are in
[`model_results.md`](model_results.md) and are recomputed in `notebooks/06_modeling.ipynb` (dev) and
`notebooks/07_evaluation.ipynb` (test).

## 1. Data, split and evaluation protocol

| Decision | What | Why |
|---|---|---|
| Unit and target | one listing; target log(asking price) | prices span three orders of magnitude; squared error on the log scale ≈ relative error |
| House groups | `split_group` (`src/clean/house_groups.py`): the `house_group_id` of notebook 03 joined with re-posts whose details differ slightly (same street + price + area within 5% + floors; the same description; the same own coordinate point + price + area) | listings of one house must stay on one side of every split |
| Test set | 15% of the house groups (`GroupShuffleSplit`, seed 2025, `data/processed/qc/model_split.csv`), official evaluation run once after the pipeline was fixed; error analysis and the demo check reuse it with the fixed model | a final estimate on listings not used to compare, tune or fit the final pipeline; not independent of the EDA, pilot models and some feature design decisions, which used the full table |
| Dev protocol | 5 folds grouped by `split_group` (`data.group_folds`), seeds 0, 1, 2 = 15 folds; medAPE recomputed from the out-of-fold (OOF) predictions | the same folds for every comparison make paired differences meaningful |
| Selection rule | a step is kept only if it lowers the mean medAPE by at least 0.1 point; within 0.1 point the simpler option is kept | seed-to-seed spread is about 0.05-0.1 point |

## 2. Features (111 columns)

| Block | Content |
|---|---|
| Structured fields (36) and regex flags (23) | numbers, missing indicators, tick-boxes and 8 categorical codes (passed to CatBoost as `cat_features`); 23 `txt_*` flags extracted from the description during cleaning. Rental income is not a feature: the parser can read a sale price as a rent. |
| Target encoding (5) | log(price per m²) by province, district, ward, street and street within district; each level shrunk towards its parent with smoothing 10 (30 for the two street levels); out-of-fold for the training rows. |
| Text (20) | TF-IDF 1-2-grams (min_df 5, 30,000 terms, sublinear) + TruncatedSVD(20) of title + description after every money expression is masked; fitted on the training rows. |
| Coordinates (6) | built from the address (`extra.old_coords`: Nominatim / OpenStreetMap street centroids, street centroids of the QuangHoDev listings, ward centroid as fallback) + distance to the city centre, two 45° rotations, `geo_level` (section 3.2). |
| External price prior (19) | statistics of log(price per m²) of all `tinixai` listings per district and street (median, count, Q25, Q75), typical attributes of the street's listings, median and count by street-front / alley, a shrunk street value and the street premium; external prices are used as listed. |
| Transfer model (2) | LightGBM trained on the external listings alone (number of trees chosen by early stopping on 5% of the external listings set aside before encoding, then refitted on all external listings), applied to our listings: `ext_model_z`, `ext_model_price_log`. Artifacts: `ext_model.csv`, `ext_model_te_*.csv`, `ext_model_meta.json`, booster `ext_model.txt.gz`; SHA-256 in `data/processed/ext_model_artifacts.sha256`. |

Shared spatial key between our listings and the external ones: new province | normalised old district, see
[`external_data.md`](external_data.md).

## 3. Selection on the development set

### 3.1 Model comparison
Seven methods on the step-A features (84 columns), same 15 folds: district baseline, OLS, Ridge, decision tree, random
forest, XGBoost, CatBoost-TE (stored run `steps_compare`). **Parameters:** each baseline method uses a set of parameters
fixed before the comparison and recorded in `config/s2.json` (`baselines`); these parameters were **not tuned on the
84 step-A features**, so the table compares the methods at a reference setting, not each method tuned equally. Result:
boosting is about 3.4 points better than the linear models; XGBoost (15.34%) and CatBoost-TE (15.28%) are on a par
(8 / 15 folds). CatBoost-TE is chosen because it takes the categorical columns directly.

### 3.2 Model improvements: feature steps A → D and the coordinate source
Every step uses the same CatBoost-TE configuration, fixed in `config/s2.json` (`stage4_params`: depth 8, learning rate
0.05, l2 1, 1,000 trees), so that only the features change: A 15.20% → B (+ coordinates built from the address) 14.74% →
C (+ external price prior) 14.57% → D (+ transfer model) 14.17%; each step gains more than 0.1 point, and A → D is
better on 15 / 15 folds.

Three coordinate options were compared on top of step A with the same six columns (NaN and `geo_level` 5 when a listing
has no point; stored run `coords3`): none 15.20%; the listing's own coordinates (Nhà Tốt API point or verified
Alonhadat geocode) 14.80%; built from the address 14.74%. Built vs own: −0.06 point (11 / 15 folds), **below the
threshold**, so this is not a claim that the built coordinates are more accurate. They are kept because they are not
worse, fewer dev listings lack a point (31 vs 563) and the demo can build them from a typed address with the same
function as in training.

### 3.3 Hyper-parameter tuning of CatBoost-TE
The final learner is tuned locally on the dev set around a predefined starting configuration T0 = depth 10, learning
rate 0.03, l2 1, 3,000 trees, random strength 1 (`config/s2.json`, `catboost_te`): 10 settings (depth 8 / 10 / 12,
learning rate with a matching number of trees, l2 1 / 3 / 10) screened on seed 0, the 3 best and T0 verified on seeds 1
and 2 (stored runs `tune_screen`, `tune_verify`). Rule fixed before the runs: the lowest 3-seed mean, but keep T0 if it
is within 0.1 point. T5 (depth 8) had 13.871% against 13.913% for T0: **T0 kept**. Cross-validation of T0 on the 111
features: 13.91% (seeds 14.04 / 13.83 / 13.87).

### 3.4 Final model and the one test evaluation
CatBoost-TE T0 fitted on all dev rows with seeds 0-4; the test prediction is the mean of the 5 seeds on the log scale
(`run_holdout.py`, run once on 08/12/2026, commit `5ac6aaa`, after a preflight of code, data, split, lookup tables and
parameters; `data/processed/qc/s2/final_run_logs/`). Test: medAPE 13.49%, within ±20% 67.2%, R² 0.895 on log price;
demo conditions (only the form's fields) 13.86% (`docs/model_results.md`, section 9). Nothing was changed after the
test. Commit `7c87b60` only casts the external count columns to float at inference; the model and the test predictions
are unchanged.

## 4. Checks of the stored runs and of the code

- Every run directory holds one run (`manifest.json` written before and after the fits with the hashes of the code,
  data, split, external and geo tables). Two validators read them, and they do not check the same things:
  - `ablation_report.check_run` (steps A-D, the coordinate options, the model comparison): status complete, output
    files unchanged (md5), current data and split = the run's inputs, one run id, every seed and fold present for the
    requested configurations, OOF file unchanged (md5) and complete (one finite prediction per dev listing and seed, on
    the fold of `fold_map.csv`). It does **not** recompute the metrics; the tables of notebook 06 and
    `docs/model_results.md` are computed from the OOF files. A code hash different from the run's is only reported.
  - `run_tune.read_run` / `choice_table` (tuning): in addition, the fold map = the grouped folds of the current dev
    rows, the registered parameters of every setting, the lookup-table hashes, and every stored validation metric
    (per seed and per fold) **recomputed** from the OOF predictions joined to the dev targets; the choice of T0 is
    recomputed from them.
- The final model and its serving state are saved in one file by `run_holdout.py` (target-encoding tables fitted on all
  dev rows, the fitted TF-IDF + SVD, categories, schema, SHA-256 of the lookup files); the predictor only applies them.
  `predictor.py --check-dev 1000` (serving state of a dev-only fit, applied to 1,000 held-out dev rows) reproduces the
  111 columns of `build_mats` within 7.2e-15 and fails above 1e-9; on the test set the predictor reproduces the final
  model's predictions within 3.55e-15.
- Exact reproduction of the stored dev numbers needs the thread settings of the runner: joblib workers with 5 BLAS /
  OpenMP threads (`--n-jobs 8` on the 40-core server); these settings must be kept to reproduce the training results.
  Other thread settings change the summation order inside the TF-IDF / SVD step, which can change individual fold
  results slightly.
- From the raw crawl (not in the repository, SHA-256 in `data/raw.sha256`), notebooks 01-03, `add_extra_fields.py` and
  `house_groups.py` rebuild the cleaned and merged tables with the same rows, order and values as the files in
  `data/processed/` (the only difference: line breaks written as `\r\n` instead of `\n` inside 21 descriptions), and
  notebooks 04-05 reproduce their outputs (README, section 7).

## 5. Limitations of the selection

1. The feature steps and the coordinate comparison used one fixed CatBoost-TE configuration, not T0; T0 was tuned
   afterwards on the full 111 features.
2. The tuning is local: 10 settings around a predefined starting configuration, not a full search.
3. The baselines of the model comparison use predefined parameters that were not tuned on the step-A features.
4. The CV after tuning on the same dev folds may be slightly optimistic; the tuning candidates differ by 0.04-0.08
   point, within the seed-to-seed spread (sd of T0: 0.11).
5. The 15 folds share training rows: fold counts and differences are descriptive, not independent tests.
6. The test set was scored once: one number per metric on 3,955 listings, without an interval; listings with an
   external match or a near-copy in dev are predicted better, and the subset without a detected match is not proven
   free of copies.
7. The EDA, the pilot models, some feature design decisions (description flags, target-encoding levels) and some
   feature metadata (category lists, missing-indicator columns, fallback centres) used the full table, including the
   listings later in the test set, so the test set is not independent of every design decision.
