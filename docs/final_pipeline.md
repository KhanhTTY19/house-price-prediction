# Final pipeline S2: decisions, provenance of the parameters, selection and limitations

This note records only what defines the final pipeline S2 and how it was chosen. The full decision log of the earlier
rounds (D01-D108), the experiment plans and the earlier results are archived outside the repository; decision ids
below (D56, D96, ...) refer to that log. Every number is on the development set (dev, 22,327 listings) unless stated
otherwise. The configuration itself is [`config/s2.json`](../config/s2.json); the stored runs are described in
[`data/processed/qc/s2/README.md`](../data/processed/qc/s2/README.md); the result tables are in
[`model_results.md`](model_results.md).

## 1. Data, split and protocol

| Decision | What | Why |
|---|---|---|
| Unit and target | one listing; target log(asking price) | prices span three orders of magnitude; squared error on the log scale ≈ relative error |
| House groups (D96) | `split_group` (`src/clean/house_groups.py`): `house_group_id` of notebook 03 joined with re-posts whose numbers differ slightly (same street + price + area within 5% + floors; the same description; the same point + price + area) | a first check found test listings with a near-copy of the same house in dev under another group id |
| Test set | 15% of the house groups (`GroupShuffleSplit`, seed 2025, `data/processed/qc/model_split.csv`), scored once after the configuration is frozen | an unbiased final estimate; no decision reads it |
| Dev protocol | 5 folds grouped by `split_group` (`data.group_folds`), seeds 0, 1, 2 = 15 folds; medAPE recomputed from the out-of-fold (OOF) predictions | the same folds for every comparison make paired differences meaningful |
| Selection rule | a step is kept only if it lowers the mean medAPE by at least 0.1 point; within 0.1 point the simpler option is kept | seed-to-seed spread is about 0.05-0.1 point |

## 2. Features (111 columns)

| Block | Decision and provenance |
|---|---|
| Structured fields (36) and regex flags (23) | cleaning stage: units, missing indicators, tick-boxes, 8 categorical codes passed to CatBoost as `cat_features`; 23 `txt_*` flags extracted from the description. Rental income is **not** a feature (the parser can read a sale price as a rent). |
| Target encoding (5) | log(price per m²) by province, district, ward, street, street within district; each level shrunk towards its parent, smoothing 10 (30 for the two street levels); out-of-fold inside the training part. Levels and smoothing from the stage-4 feature configuration of round 3 (D98, data version 2). |
| Text (20) | TF-IDF 1-2-grams (min_df 5, 30,000 terms, sublinear) + TruncatedSVD(20) of title + description after **every money expression is masked**; fitted on the training rows. The residual text Ridge of the earlier rounds was removed (section 4). |
| Coordinates (6) | **built from the address** (`extra.old_coords`: Nominatim / OSM street centroids, external street centroids from the QuangHoDev listings, ward centroid as fallback) + distance to the city centre, two 45° rotations, `geo_level`. Chosen over the listing's own coordinates (section 3.3). |
| External price prior (19) | medians, quartiles and counts of log(price per m²) of the `tinixai` listings per street / district, by street-front / alley (D79, D100); prices **used as listed** (no time shift, section 4). |
| Transfer model (2) | LightGBM trained on the external listings alone, applied to ours: `ext_model_z`, `ext_model_price_log` (D79); early stopping on a split of the external listings (C-02 fix). Artifacts reused as pinned (`ext_model.csv`, `ext_model_te_*.csv`, `ext_model_meta.json`, booster `ext_model.txt.gz`; SHA-256 in `data/processed/ext_model_artifacts.sha256`, identical to the accepted no-shift set). |

Shared spatial key between our listings and the external ones: new province | normalised old district (D56), see
[`external_data.md`](external_data.md).

## 3. Selection on dev

### 3.1 Method comparison
Seven methods on the step-A features (84 columns), same 15 folds: district baseline, OLS, Ridge, decision tree, random
forest, XGBoost, CatBoost-TE (run `20261208-061144`). **Parameter provenance:** the `global_best` of the nested random
search of round 3, stage 1 (D97, `run_compare.py`, 07/12/2026, data version 2, same dev rows and grouped folds) on the
**round-1 feature set (64 columns)**; they were **not re-tuned** on the step-A features. The table therefore compares
methods at a reference setting; it does not show each method tuned equally on S2. Result: boosting ≈ 3.4 points better
than the linear models; XGBoost (15.34%) and CatBoost-TE (15.28%) on a par (8 / 15 folds). CatBoost-TE is kept as the
learner because it takes the categorical columns directly and was the tuned model of the earlier rounds.

### 3.2 Feature steps A → D
CatBoost-TE with the **stage-4 parameters** (depth 8, learning rate 0.05, l2 1, 1,000 trees; D98) for every step, so
that the steps are compared with one fixed learner: A 15.20% → B (+ built coordinates) 14.74% → C (+ external prior)
14.57% → D (+ transfer model) 14.17%; each step more than 0.1 point, A → D better on 15 / 15 folds.

### 3.3 Coordinates: three options
Same six columns, NaN and `geo_level` 5 when a listing has no point: none 15.20%; own coordinates of the listing (Nhà Tốt
API point or verified Alonhadat geocode) 14.80%; built from the address 14.74% (run `20261208-133343`). Built vs own
−0.06 point (11 / 15 folds) is **below the threshold**: this is not a claim that the built coordinates are more
accurate. They are kept because they are not worse, fewer dev listings lack a point (31 vs 563) and the demo builds them
from the typed address with the same function as in training.

### 3.4 Parameters of the final learner (T0)
T0 = depth 10, learning rate 0.03, l2 1, 3,000 trees, random strength 1. **Provenance:** the random search
`cat_te_wide` of round 3 (D102, 12 configurations, inner grouped 3-fold) on the feature combination of that time, which
still had both coordinate sets and the nearest-neighbour prices. **Check on S2:** local tuning of 10 settings around T0
(screen on seed 0, the 3 best + T0 verified on seeds 1-2; runs `20261208-075558`, `20261208-122113`), with the rule
fixed before the runs: the lowest 3-seed mean, but keep T0 if it is within 0.1 point. T5 (depth 8) had 13.871% vs T0
13.913%: **T0 kept**. Final cross-validation of T0 on S2: 13.91% (14.04 / 13.83 / 13.87).

### 3.5 Final model and the one test evaluation
CatBoost-TE T0 fitted on all dev rows with seeds 0-4; the test prediction is the mean of the 5 seeds on the log scale
(`run_holdout.py`). No ensemble across libraries is used. Run once on 08/12/2026 from commit `5ac6aaa` after a
preflight (code = commit, data / split / lookup hashes = the accepted runs, 22,327 dev / 3,955 test, artifacts, dev
feature parity, 111 features, T0, seeds 0-4; `data/processed/qc/s2/final_run_logs/`): test medAPE 13.49%, within ±20%
67.2%, R² 0.895 (log); demo conditions 13.86% (`docs/model_results.md`, section 9). Nothing was changed after the test.
The later commit `7c87b60` only casts the external count columns to float at inference (a single listing whose lookup
keys all match was refused by the dtype check); the model and the test predictions are unchanged.

## 4. Simplification of 08/12/2026

The earlier pipeline also had spatial k-NN prices (own and external listings), a hedonic time shift of the external
prices and a residual text Ridge stacked on the ward encoding. On 08/12/2026 these three branches were **removed to keep
the final pipeline simple**. Their code is archived outside the repository, so this document reports **no numbers** for
configurations that contain them, and the difference between the earlier full configuration and S2 is **not**
attributed to any single branch (several components changed at the same time).

The decision run `20261208-034917` stays in `data/processed/qc/s2/ablation_decision` because its S4 and S2 rows are
steps C and D (section 3.2); the current code reproduces them (section 5). Its other rows belong to the archived
configurations and are not results of this repository. The transfer model is kept: removing it (D → C) costs 0.40
point on dev.

Not used in S2 and archived with the earlier rounds: price-per-m² target, poster type, text embeddings (PhoBERT, e5),
tail weights, a Hồ Chí Minh City-only model, prediction intervals (CQR), ensembles across libraries.

## 5. Validation of the stored runs and of the code

- Every run directory holds one run (`manifest.json` written before and after the fits with the hashes of the code,
  data, split, external and geo tables). Two validators read them, and they do not check the same things:
  - `ablation_report.check_run` (steps A-D, B_own, method comparison): status complete, output files unchanged
    (md5), current data and split = the run's inputs, one run id, every seed and fold present for the requested
    configurations, OOF file unchanged (md5) and complete (one finite prediction per dev listing and seed, on the fold
    of `fold_map.csv`). It does **not** recompute the metrics; the tables of notebook 06 and `docs/model_results.md` are
    computed from the OOF files. A different code hash is only reported (the runs were made with the code before the
    clean-up).
  - `run_tune.read_run` / `choice_table` (tuning): in addition, the fold map = the grouped folds of the current dev
    rows, the registered parameters of every setting, the lookup-table hashes, and every stored validation metric
    (per seed and per fold) **recomputed** from the OOF predictions joined to the dev targets; the choice of T0 is
    recomputed from them.
- After the repository clean-up the feature matrices built by the cleaned code were compared with those of the accepted
  code (configurations A, B, B_own, S4, S2; seed 0, fold 0, train and validation): identical names, order, dtypes,
  missing values and values. The final model and its serving state are saved in one file by
  `run_holdout.py` (target-encoding tables fitted on all dev rows, the fitted TF-IDF + SVD, categories, schema, SHA-256
  of the lookup files); the predictor only applies them. `predictor.py --check-dev 1000` (serving state of a dev-only
  fit, made by `run_holdout`'s code, applied to 1,000 held-out dev rows) reproduces the 111 columns of `build_mats`
  within 7.2e-15 and fails above 1e-9.
- Control fit (08/12/2026, one fit, S2, stage-4 parameters, seed 0, fold 0) on the compute server with the settings of
  the accepted run (same interpreter and library versions, joblib worker with 5 BLAS / OpenMP threads, 5 CatBoost
  threads, same inputs by md5): the accepted code and the cleaned code build identical matrices (all 111 columns, target,
  offset, categorical columns), and the cleaned code reproduces the stored out-of-fold predictions (max |diff| 4e-15,
  the rounding of the stored file) and the fold medAPE (14.584%). A first control fit run with BLAS forced to one thread
  differed (14.762%): with one BLAS thread the 20 TF-IDF / SVD columns change by up to 8e-6 (summation order), every
  other column is identical, and CatBoost's splits amplify the difference. Runs must therefore keep the joblib worker
  thread setting of the runner (`--n-jobs 8` on the 40-core server) to reproduce the stored numbers exactly.

## 6. Limitations of the selection

1. The feature steps and the coordinate comparison used the stage-4 parameters, not T0; T0 was chosen afterwards on
   the full S2 features.
2. T0 itself comes from a search on an earlier feature combination; the local check covers 10 settings around it, not
   a new search.
3. The baselines of the method comparison were tuned on another feature set and not re-tuned.
4. The CV after tuning on the same dev folds may be slightly optimistic; the tuning candidates differ by 0.04-0.08
   point, within the seed-to-seed spread (sd of T0: 0.11).
5. The three branches removed on 08/12/2026 were removed for simplicity, not because each was shown to be useless on
   S2; the repository contains no comparison of S2 with them (section 4).
6. The 15 folds share training rows: fold counts and differences are descriptive, not independent tests.
7. The test set was scored once (section 3.5): one number per metric on 3,955 listings, without an interval; listings
   with an external match or a near-copy in dev are predicted better, and the subset without a detected match is not
   proven free of copies.
