# Modelling experiment plan (one automated run)

> Status: **RUN ON 29/11/2026** on rack (tmux `house`). Results: `docs/model_results.md`, decisions D64–D77 (round 1) and D78–D85 (round 2, section 11) in `docs/decision_log.md`, log `data/processed/qc/model_run_log.md`.
> **Deviations from the plan:** (i) stage 4 was extended with `run_improve.py` following the request "bring medAPE as low as possible": ensemble of 4 GBMs × seeds, street encoding, TF-IDF, target change, two more tuning rounds (round 2 with a wide grid because round 1 hit the boundary); (ii) segment thresholds changed from terciles to 3/10 billion (D71); (iii) holdout uses 5 seeds instead of 3 and adds CQR by price bin; (iv) `report.py` runs on rack because the personal machine lacks pyarrow; (v) everything finished in ≈ 1.5 machine hours instead of the estimated 3 hours.
> Goal: go from the clean data `data/processed/housing_merged.csv` (23 139 listings × 68 columns) to the official model table, price segments, prediction intervals and error analysis, then update the README / decision handbook. The person running it analyses the results and decides the next step on their own, following the rules in section 7.

---

## 0. Environment constraints and principles

**Compute: server `rack`** (SSH host already in `~/.ssh/config`, key `id_ed25519_rack`): 40 CPUs, 125 GB RAM, 2× RTX 2080 Ti, system Python 3.8 **without sklearn**, conda at `/opt/anaconda`. The personal machine (4 CPUs, 7 GB) is only used to write code and read results, not to run experiments.

Setup on rack (once):
```bash
conda create -y -p ~/envs/house python=3.10
~/envs/house/bin/pip install pandas==2.1.4 numpy==1.24.3 scipy scikit-learn==1.3.2 pyarrow matplotlib joblib catboost lightgbm xgboost
mkdir -p ~/house-price
```
Sync code and data with `rsync` (no GitHub token needed), **excluding** `data/raw`, `data/chrome_profile`, `*.log`, `.git`:
```bash
rsync -az --exclude data/raw --exclude data/chrome_profile --exclude '*.log' --exclude .git \
  capstone_progress/ rack:~/house-price/
```
Results (`data/processed/qc/model_*`, `docs/figures/model_*`, `data/processed/model_final.joblib`) are rsynced back to the personal machine after each stage. Run in the background with `tmux` on rack. No GPU is needed for 23 thousand rows; if CatBoost can use `task_type=GPU`, try it, but it is not required.

**Parallelisation (budget of 20 cores, leaving 20 for other people on the shared machine):**
- *Level 1, within one fit:* each GBM fit uses **4 threads** (`n_jobs=4` / `thread_count=4` / `OMP_NUM_THREADS=4`). Do not let the library grab all 40 cores, because when several fits run at once they compete (oversubscription) and end up slower than running sequentially.
- *Level 2, across random search configurations and outer folds:* `joblib.Parallel(n_jobs=5)` → 5 fits × 4 threads = 20 cores. Per model: 5 outer × 12 configurations × 3 inner = 180 fits, split over 5 workers → ≈ 36 sequential fits per worker.
- *Level 3, across models:* do **not** run the 5 models at once (would exceed 20 cores). Run the models one after another in `run_compare.py`, each already parallel at level 2. Exception: Ridge and B0 are very light; run them first, outside the budget.
- *Across stages:* stage 2 (B1/B2) and stage 3 (A2/B3/C3) only need the OOF predictions and the winning configuration of stage 1 and are independent of each other → run in **two tmux windows in parallel**, 10 cores each. Stage 4 (TF-IDF) runs in parallel with stage 3 if RAM allows (it does, 125 GB).
- Every script accepts `--n-jobs` and `--threads-per-fit` for quick adjustment if the machine is busy (check `nproc` and `uptime` before running; if load > 20, cut down to 10 cores).
- **Yield resources to the project owner's other projects:** every script runs via `nice -n 10 python ...` so the OS prioritises other processes when competing for CPU; no GPU use. On 29/11/2026 rack had 40 cores (load ≈ 4), 125 GB RAM (22 in use), 6 GPUs (1 busy) → after taking 20 cores there are still ≈ 16 cores, 100 GB and 5 GPUs for other work. If the other project needs > 16 CPU cores, drop to `--n-jobs 3 --threads-per-fit 4` (12 cores); stage 1 then stretches to ≈ 2 hours.

**Git rules (requested by the project owner, 29/11/2026):**
- Do not edit branch `hanh` directly. Create a new branch `model-experiments` from `hanh`; every change is committed there.
- Identity: `khanhtty19 <khanhtty19@users.noreply.github.com>` (already configured in the repo). Do **not** add a `Co-Authored-By` trailer or any AI attribution to commits.
- Commit messages follow the convention in use in the repo (`add: eda`): `type: subject`, lower case, short English, no trailing period. Types used: `add`, `update`, `fix`, `docs`, `refactor`, `chore`. Examples: `add: model comparison pipeline`, `docs: model experiment plan`, `update: readme with final model results`. One commit per stage; do not squash everything into one.
- The remote is HTTPS and pushing needs a token → **commit locally only, do not push**. The project owner pushes.

**Anti-leakage principles** (inherited from the decision handbook, section "anti-leakage rules"):
- Target: `log(price_vnd)`. Forbidden features: `price_per_m2_vnd`, `price_raw`, `outlier_price_per_m2`, raw `title`, raw `description`, every id, `posted_date`, `url`.
- Every learned parameter (target encoding, flag selection, segment thresholds, imputation medians, scaler, TF-IDF vocabulary, conformal quantile) is learned only on the train part of the current fold.
- Split by `house_group_id` at every level (holdout, outer, inner).
- The holdout test set is touched **exactly once**, in stage 5.

**Do not touch:** notebooks 01–05, `src/model_check/readiness_check.py` (kept as evidence of the exploratory stage), the data in `data/processed/*.csv`. New code goes in `src/model/`. New results go to `data/processed/qc/model_*.csv` and `docs/figures/model_*.png`. No git commits unless told to.

**Logging:** every run is recorded in `data/processed/qc/model_run_log.md` (start/end time, configuration, result summary, decisions drawn). This is the fastest place to catch up.

---

## 1. Code structure to be created

```
src/model/
├── data.py        load + row filtering + holdout split (fixed seed 2025) + group folds
├── features.py    build_features(df, train_idx, apply_idx, cfg) → X_train, X_apply, column names
│                  includes: numeric/log, missing flags, categorical encoding, hierarchical TE (OOF within train),
│                  txt_* flag selection on train (A3), optional TE levels (C1), optional TF-IDF (C2)
├── models.py      factory: baseline, ridge, hgb, lightgbm, xgboost, catboost + parameter grids
├── evaluate.py    metrics (medAPE, within10/20, R² log, bias), by decile/province/source/house type
├── run_compare.py Stages 1–2: nested CV, comparison, save OOF
├── run_post.py    Stage 3: segments, prediction intervals, group importance, HN/small provinces
├── run_holdout.py Stage 5: fit on all of dev with the winning configuration, score test once
└── report.py      plots + markdown tables to paste into README/report
```

The hierarchical TE logic and missing flags are **copied from** `readiness_check.py` (already verified), only wrapped into a function that takes train/apply indices.

---

## 2. Stage 0: preparation and smoke test (≈ 30 minutes)

1. `git checkout -b model-experiments` from `hanh`. Commit this plan file: `docs: model experiment plan`.
2. Create the conda env on rack, rsync code and data up (commands in section 0). Check that catboost, lightgbm and xgboost import on rack.
3. Create the code skeleton of section 1.
4. **Holdout** split: `GroupShuffleSplit(test_size=0.15, random_state=2025)` by `house_group_id` → ~3 470 test listings, ~19 670 dev listings. Save `data/processed/qc/model_split.csv` (listing_uid, split). Check that the province/house type/source distributions on both sides are close (gap < 2 percentage points).
5. Smoke test: run default HGB on **1 outer fold** of dev and compare with readiness_check (must give medAPE ≈ 16–17 %). Deviation > 1 point → stop and find the bug before the full run.

---

## 3. Stage 1: model comparison with tuning (A1 + A3 + C1) (≈ 2–3 hours)

**Framework:** dev → `GroupKFold(5)` outer. Within each outer-train, tune with `GroupKFold(3)` inner using **random search over 12 configurations** (no full grid, weak machine). Select by inner medAPE. Refit on outer-train with the winning configuration, predict outer-test. Save OOF. Tuning uses seed 0; afterwards **rerun each model's winning configuration with seeds 1 and 2** (no retuning) to get a standard deviation.

**Models and grids:**

| Id | Model | Tuning |
|---|---|---|
| B0 | Median price/m² of the old district × area | none |
| R1 | Ridge + one-hot + location TE | alpha ∈ {1, 3, 10, 30, 100} |
| H1 | HistGradientBoosting + TE | lr {0.03, 0.05, 0.1}, max_leaf_nodes {15, 31, 63}, min_samples_leaf {10, 20, 50}, l2 {0, 1, 3}, max_iter {300, 600} with early stopping |
| L1 | LightGBM + TE | like H1 + num_leaves, feature_fraction {0.7, 0.9}, bagging |
| X1 | XGBoost + TE | similar, max_depth {4, 6, 8}, subsample, colsample |
| C1 | CatBoost with **cat_features = province, old district, ward, house type, legal status…** (built-in ordered TE, **no** hand-written TE) | depth {4, 6, 8}, lr {0.03, 0.05, 0.1}, l2 {1, 3, 10}, iterations 1000 with early stopping |
| C2 | CatBoost + hand-written TE (to compare with C1) | as C1 |

**Feature variants (run on the winning model above, no retuning):**

- A3: select txt_* flags on train with Ridge on the residual of log(price/m²), keep flags with |t| ≥ 4 (exactly rule D41). Compare with using all 32 flags and with the fixed 23 flags.
- C1a: TE with an extra ward × house type level. C1b: TE without the ward level (province and district only). C1c: TE with an extra district × house type level.

**Outputs:** `model_compare_results.csv` (one row = model × seed), `model_compare_best_params.json`, `model_oof_predictions.parquet` (listing_uid, y, prediction per model), figure `model_compare.png`.

**Expectations:** the best GBM reaches 14.5–15.5 % medAPE; the 4 GBMs differ by < 1 point; A3 worsens by ≤ 0.5 points; C1 variants ± 0.5 points.

---

## 4. Stage 2: the two price tails and prediction intervals (B1 + B2) (≈ 1 hour)

On the winning model of stage 1 (assumed HGB or LightGBM; if CatBoost wins, use CatBoost, it also supports sample_weight and the Quantile loss).

**B1 sample weights:** `w = 1 + α·|log(price) − median_train|`, α ∈ {0, 0.5, 1, 2}. Measure: overall medAPE, bias by decile (D1, D10), within20 by decile. Plot the Pareto curve overall medAPE ↔ |bias D1| + |bias D10|.

**B2 quantile loss:**
- q = 0.5 vs squared loss: medAPE, MAPE, R².
- q = 0.1 and 0.9 → 80 % prediction interval. Measure actual coverage on OOF, by decile and by province.
- If coverage < 78 %: simple **conformal** adjustment: on outer-train compute the 0.9 quantile of |log residual| (or of the score normalised by the quantile interval), widen the interval on outer-test. Re-measure coverage and median width.

**Outputs:** `model_weights_sweep.csv`, `model_intervals.csv`, figures `model_bias_by_decile.png`, `model_interval_coverage.png`.

**Expectations:** α ≈ 1 brings D1/D10 bias within ±10 % with medAPE worsening by ≤ 0.7 points; conformal brings coverage to 79–81 %.

---

## 5. Stage 3: post-processing on OOF (A2 + B3 + C3 + D1) (≈ 1 hour)

**A2 price segments.** **Fixed thresholds at 3 billion and 10 billion** (settled: terciles depend on the sample mix of 72 % Ho Chi Minh City and mean nothing to users; a 3-component GMM on log price gives centres 2.1 / 5.9 / 15.2 billion with weights 20/58/22, matching these round thresholds). Two approaches:
1. Threshold the OOF predicted price of the winning model.
2. A direct classifier (HGB classifier or CatBoostClassifier) with the same features and the same folds.
Measure accuracy, macro-F1, per-class F1, confusion matrix, and "accuracy allowing one class off". Also run within-fold terciles for comparison with the progress report. **One extra table:** relative segment by district (predicted price/m² vs the district's price/m² terciles in train); reported only, not optimised.

**B3 Hà Nội and small provinces.** (i) A separate Ho Chi Minh City-only model evaluated on Ho Chi Minh City, compared with the general model scored on Ho Chi Minh City. (ii) TE smoothing m ∈ {10, 30, 100} scored separately on Hà Nội and "other provinces". Conclusion of the form "lack of data or lack of model".

**C3 group importance** of the winning model, permuting by feature group on **all 5 outer folds**, 8 repeats per group. Table + figure.

**D1 price drift adjustment.** Cannot be experimented on (no future test set). Write a function `adjust_for_month(pred_log, city, target_month)` using the slopes from `time_forward_test.csv` (Hà Nội 0.0157 log/month, Ho Chi Minh City 0.0042) anchored at November 2026, added to the prediction. Write a short procedure paragraph and one numerical example into the report.

---

## 6. Stage 4: TF-IDF on descriptions (C2) (≈ 1.5 hours, **depending on results**)

Only done once stages 1–3 are finished with no bugs to fix. Steps:
1. Mask monetary amounts in title + description with regex (`\d+[.,]?\d*\s*(tỷ|ty|tr|triệu|billion|million)`, `giá\s*[:\-]?\s*\S+`), mask phone numbers (already masked), mask areas (already a column).
2. TF-IDF word 1–2-grams, min_df = 5, max_features 30 000, fitted **on the fold's train part**.
3. Two ways to feed the GBM: (a) TruncatedSVD with 30 components; (b) Ridge on TF-IDF predicting the residual of log(price/m²) after TE, taking the OOF prediction as 1 feature (stacking).
4. Compare with the winning model without text. **Mandatory leakage check:** print the 30 n-grams with the largest Ridge weights; if monetary amounts or price-related words appear → masking is insufficient, fix and rerun.

**Expectations:** improvement of 0.3–1 point. If < 0.2 points → not included in the final model (costly, hard to explain), only the result is recorded.

---

## 7. Rules for deciding on our own when results deviate from expectations

| Situation | Action |
|---|---|
| Smoke test deviates > 1 point from 16.25 % | Stop. Compare step by step with readiness_check (same folds, same parameters) until they match. |
| Random per-listing split beats the group split by > 1 point, or label shuffling gives R² > 0.05 | Leakage. Stop, find the leaking column (print importances), fix, rerun stage 1. |
| Tuning beats defaults by < 0.3 points | Keep the readiness_check default parameters as the "final model" (simpler), say so explicitly. |
| One GBM beats the other GBMs by > 1.5 points | Suspicious. Recheck folds, whether early stopping looks at test, whether CatBoost TE uses test labels. Accept only if it repeats on all 3 seeds. |
| Sample weights worsen medAPE by > 1 point at every α | No weights in the final model; report the trade-off; try the quantile model q=0.5 instead. |
| Conformal still < 78 % coverage | Check residuals by decile; try conformal **by predicted decile** (wider intervals at the two ends). |
| A2 accuracy < 60 % | Look at the confusion matrix: if errors are mostly adjacent classes → normal, also report "one class off". If many low↔high errors → bug in the mapping. |
| TF-IDF improves by > 2 points | Too good to be true. Recheck price masking, print top n-grams, check that Ridge OOF uses the right folds. |
| Any run > 4 hours or RAM > 6 GB | Reduce random search to 8 configurations, inner 3 → 2 folds, CatBoost iterations 1000 → 500; record it. |
| catboost/lightgbm installation fails | Drop that library, keep xgboost + HGB, note it in the log and the report. |

Every decision is recorded as **D64, D65, …** in `docs/decision_log.md` following the template "chose A, not B, why, evidence".

---

## 8. Stage 5: holdout test and writing up (≈ 1 hour)

1. Choose the **final configuration**: the winning model of stage 1, with (or without) B1 weights according to the Pareto curve, with the best A3/C1 feature set, with TF-IDF if it meets the threshold in section 6. Selection principle: lowest OOF medAPE **among configurations with |bias D1|, |bias D10| ≤ 15 %**; ties go to the simpler one.
2. Fit on all of dev (3 seeds, average the predictions). Score test **once**: medAPE, within20, R², bias by decile, by province, segment accuracy/F1, 80 % interval coverage.
3. Save the model `data/processed/model_final.joblib` (with TE tables, flag list, conformal threshold) and `model_holdout_results.csv`.
4. Update:
   - `README.md` section 3.2 → "Official model", section 4.2 new table, section 6 remove items already done, add segment and prediction interval results.
   - `docs/decision_log.md` D64+ and the "defence question set" section, adding: why the 3/10 billion thresholds, why no per-segment model, why CatBoost/LightGBM, what sample weights trade off.
   - `requirements.txt`: add catboost, lightgbm.
   - `docs/experiment_plan.md` (this file): change the status and record "what was done differently from the plan".

---

## 9. Time budget and run order

Estimates with the parallelisation of section 0 (20 cores on rack); the "sequential" column is for a single worker:

| Stage | Parallel (rack) | Sequential | Can be skipped if short of time? |
|---|---|---|---|
| 0 Branch, rack env, rsync, smoke test | 30 minutes | 30 minutes | No |
| 1 Comparison + tuning (5 workers × 4 threads) | 40–60 minutes | 2–3 hours | No (grid can be shrunk) |
| 2 Weights, quantile, conformal | 20 minutes | 1 hour | No |
| 3 Post-processing A2, B3, C3, D1 (together with 2) | 20 minutes | 1 hour | B3 can be skipped |
| 4 TF-IDF (together with 3) | 40 minutes | 1.5 hours | Yes |
| 5 Holdout + writing | 1 hour (mostly writing) | 1 hour | No |
| **Total** | **≈ 3 hours**, of which ≈ 2 hours machine time | ≈ 6–8 hours | |

Run order on rack (tmux session `house`):
```
window 0: run_compare.py --n-jobs 5 --threads-per-fit 4     # stage 1, wait for completion
window 0: run_post.py --part weights,intervals --n-jobs 2 --threads-per-fit 4   # stage 2
window 1: run_post.py --part segments,regions,importance --n-jobs 2 --threads-per-fit 4   # stage 3, in parallel with 2
window 2: run_text.py --n-jobs 2 --threads-per-fit 4         # stage 4, in parallel with 3
window 0: run_holdout.py                                      # stage 5, after everything is done
```
Each script writes its own log `data/processed/qc/model_run_<name>.log` and one summary line to `model_run_log.md` when it finishes.

---

## 10. What is NOT done in this run (considered; reasons in the conversation of 29/11/2026)

- No mixing of external 2023–2026 data into the main model (different sources, different addresses, year confounded with source, D55).
- No macro variables (interest rates, CPI): 7 weeks of data, the variable is constant.
- No separate model per price segment (chicken-and-egg loop at prediction time; B1/B2 address the same problem).
- No neural networks, no k-NN.
- No coordinates (C4) in this run: different data, left as future work.
- No additional crawling.

---

## 11. Round 2 (29/11/2026, after the 14.1 % test result): new sources of information. **RUN**, results D78–D85 in the handbook

The user asked to bring medAPE as low as possible, with no constraint on compute cost. The noise floor measured from the same house
posted several times is 5.9 % (counting same-price copies) to 11.1 % (excluding copies), so the remaining headroom lies in **new
information**, not in algorithms. Section 10 above is relaxed: external data and coordinates are used, but only on the input side; the test set
of 3 466 listings stays unchanged so results remain comparable with 14.1 %. Code: `src/model/tables/{external_prices,external_model,geocode,osm_streets,external_coords}.py`, `src/model/{extra,run_round2}.py`; the second test scoring uses `run_holdout.py --final model_round2_final.json --tag _r3`.

| Step | Source | How it enters the model | Expectation |
|---|---|---|---|
| `ext` | tinixai, 1.22 million house listings (06/2025–03/2026), key province\|district\|street | median log price/m² by street and by district (shifted to 03/2026 using the price drift slope), listing count, interquartile range, street premium over the district; a lookup table that does not use our own prices → no leakage | 0.3–1.0 points; covers 74 % of listings at street level, median 413 listings per street |
| `geo` | street centroid coordinates: Nominatim (1 request/second, slow at ~5 s per query, so wards go first), OSM Vietnam offline (Geofabrik .pbf, street name matched within a 4 km radius of the ward centroid), street centroids from 17 thousand Ho Chi Minh City listings with lat/lng; fallback to the ward centroid | lat, lon, distance to the centre, coordinate confidence level, k-nearest-neighbour price (OOF within train), external k-nearest-neighbour price (Ho Chi Minh City, 12.7 thousand listings from 11–12/2025) | 0.3–1.0 points |
| `emb` | PhoBERT-base-v2 and multilingual-e5-base on title + description with prices masked (rack GPU) | OOF ridge on the location residual + 16 PCA components | 0–0.3 points over TF-IDF |
| `weight` | — | weights 1/n or 1/√n by the number of listings of the house in train | ≤ 0.3 points |
| combo / tune / final | — | as in stage 4: keep steps ≥ 0.1 points, ablation of each piece, retune hyperparameters (xgb_wide), ensemble of 5 GBMs × 3 seeds, try NNLS stacking scored on a different seed | — |

Rules kept: every comparison on dev with the same GroupKFold(5) × 3 seeds; the test set is scored once more only when dev beats
the 14.68 % ensemble by at least 0.3 points, and it is stated explicitly that this is the second test scoring. External data must not be used
to select test listings or alter test labels.
