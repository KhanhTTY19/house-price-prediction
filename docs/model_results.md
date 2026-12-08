# Modelling results: the final pipeline

Every number below is on the **development set** (22,327 listings; 5 folds grouped by `split_group` × seeds 0, 1, 2 =
15 folds), with metrics recomputed from the out-of-fold (OOF) predictions of the stored runs in
`data/processed/qc/s2/` (see its `README.md`); `notebooks/06_modeling.ipynb` recomputes the tables from those files.
Sections 1-8 are on the development set (dev CV); section 9 is the held-out test set (3,955 listings), scored once,
and the demo evaluation. Decisions and parameter provenance:
[`final_pipeline.md`](final_pipeline.md). medAPE = median absolute percentage error; differences in points.

## 1. Model comparison (step-A features, 84 columns)

Run `20261208-061144`. Each baseline uses parameters fixed before the comparison (`config/s2.json`, `baselines`),
**not tuned** on these features. "vs step A" = difference of the 3-seed means; folds counted over the 15 folds.

| Method | medAPE | sd seeds | within ±20% | R² (log) | vs step A | Folds worse / better |
|---|---:|---:|---:|---:|---:|---|
| Baseline: district price/m² × area | 26.44 | 0.02 | 39.1 | 0.663 | +11.25 | 15 / 0 |
| OLS | 18.78 | 0.03 | 52.7 | not meaningful* | +3.59 | 15 / 0 |
| Ridge | 18.75 | 0.02 | 52.7 | 0.822 | +3.56 | 15 / 0 |
| Decision tree | 21.11 | 0.10 | 47.8 | 0.752 | +5.92 | 15 / 0 |
| Random forest | 16.19 | 0.07 | 58.7 | 0.840 | +0.99 | 15 / 0 |
| XGBoost | 15.34 | 0.04 | 61.0 | 0.861 | +0.14 | 11 / 4 |
| CatBoost-TE (baseline parameters) | 15.28 | 0.15 | 61.4 | 0.867 | +0.09 | 7 / 8 |
| *Step A: CatBoost-TE, step-comparison configuration* | *15.20* | *0.08* | *61.4* | *0.867* | | |

\*OLS: a few rows with absurd predictions (rare categories) make MAPE / MAE / RMSE infinite on the price scale and R²
on log price hugely negative; medAPE is finite. The run directory also holds rows of configurations that are not part
of the comparison (see `data/processed/qc/s2/README.md`).

## 2. Feature steps A → D (CatBoost-TE, one fixed configuration: depth 8, learning rate 0.05, l2 1, 1,000 trees)

A, B: run `20261208-061144`; C, D: run `20261208-034917`; same fold map.

| Step | Columns | medAPE (sd) | within ±20% | R² | vs previous | Folds better |
|---|---:|---:|---:|---:|---:|---|
| A: structured + regex flags + target encoding + TF-IDF/SVD | 84 | 15.20 (0.08) | 61.43 | 0.867 | | |
| B: + coordinates built from the address | 90 | 14.74 (0.02) | 62.77 | 0.876 | −0.46 | 13 / 15 |
| C: + external price prior (config `S4`) | 109 | 14.57 (0.06) | 63.71 | 0.882 | −0.17 | 12 / 15 |
| D: + transfer model (config `S2`, **final pipeline**) | 111 | 14.17 (0.05) | 64.34 | 0.884 | −0.40 | 14 / 15 |

A → D: −1.02 points, better on 15 / 15 folds.

## 3. Three coordinate options (on top of step A)

B_own: run `20261208-133343` (same fold map, same parameters, only the coordinate source differs from B).

| Option | medAPE (sd) | Seeds 0 / 1 / 2 | within ±20% | R² | vs A | Folds better than A |
|---|---:|---|---:|---:|---:|---|
| A: no coordinates | 15.20 (0.08) | 15.27 / 15.20 / 15.12 | 61.43 | 0.867 | | |
| B_own: the listing's own coordinates | 14.80 (0.05) | 14.84 / 14.82 / 14.74 | 62.64 | 0.875 | −0.40 | 15 / 15 |
| **B: built from the address** | **14.74** (0.02) | 14.75 / 14.75 / 14.71 | 62.77 | 0.876 | −0.46 | 13 / 15 |

B vs B_own: −0.06 point, better on 11 / 15 folds (below the 0.1-point threshold).

| | Built (B) | Own (B_own) |
|---|---|---|
| Dev listings without a point | 31 (0.1%) | 563 (2.5%) |
| `geo_level` | 0 street, sure: 18,734 · 1 street, less sure: 523 · 2 ward centroid: 3,039 · 5 none: 31 | 0 Nhà Tốt point on an OSM object or verified Alonhadat geocode: 10,930 · 1 Nhà Tốt point without OSM object: 10,245 · 3 Alonhadat, district check only: 589 · 5 none: 563 |

## 4. Hyper-parameter tuning of CatBoost-TE (local, around T0)

Screening, seed 0 (run `20261208-075558`):

| Setting | depth | lr | l2 | trees | medAPE | train medAPE | within ±20% | R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T0 | 10 | 0.03 | 1 | 3000 | 14.04 | 2.45 | 64.9 | 0.886 |
| T1 | 10 | 0.02 | 1 | 4000 | 13.86 | 2.94 | 65.0 | 0.886 |
| T2 | 10 | 0.05 | 1 | 2000 | 14.07 | 2.08 | 64.6 | 0.884 |
| T3 | 10 | 0.03 | 10 | 3000 | 13.96 | 6.08 | 65.0 | 0.886 |
| T4 | 10 | 0.03 | 1 | 4000 | 14.03 | 1.48 | 65.1 | 0.886 |
| T5 | 8 | 0.03 | 1 | 3000 | 13.92 | 6.35 | 65.0 | 0.887 |
| T6 | 8 | 0.03 | 10 | 3000 | 14.07 | 9.10 | 64.7 | 0.886 |
| T7 | 8 | 0.05 | 3 | 2000 | 14.04 | 6.78 | 64.7 | 0.886 |
| T8 | 12 | 0.03 | 1 | 3000 | 14.15 | 0.63 | 64.5 | 0.880 |
| T9 | 12 | 0.03 | 10 | 3000 | 14.10 | 3.16 | 64.5 | 0.882 |

Verification of the 3 best + T0 on seeds 1, 2 (run `20261208-122113`):

| Setting | Seeds 0 / 1 / 2 | 3-seed mean | sd |
|---|---|---:|---:|
| T5 | 13.92 / 13.79 / 13.90 | 13.871 | 0.073 |
| T1 | 13.86 / 13.90 / 13.87 | 13.874 | 0.019 |
| **T0** | 14.04 / 13.83 / 13.87 | 13.913 | 0.112 |
| T3 | 13.96 / 13.92 / 13.96 | 13.949 | 0.026 |

Rule fixed before the runs: lowest 3-seed mean, keep T0 if within 0.1 point → **T0 kept** (0.042 point from T5).

## 5. Final cross-validation (T0 on the 111 features)

OOF of T0 from the tuning runs; nothing refitted.

| Seed | medAPE | within ±10% | within ±20% | R² | MAE (million VND) | median bias |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 14.04 | 37.5 | 64.9 | 0.8857 | 2,208 | −0.28% |
| 1 | 13.83 | 37.8 | 65.2 | 0.8854 | 2,202 | −0.43% |
| 2 | 13.87 | 37.9 | 65.1 | 0.8858 | 2,187 | −0.50% |
| **Mean** | **13.91** (sd 0.11) | 37.7 | 65.1 | 0.8856 | 2,199 | |

Mean of the 3 seeds' OOF predictions per listing: 13.65%, within ±20% 65.6%, R² 0.888 (a valid OOF number, but the
seeds use different fold splits; it is not the number of the final 5-seed model). Refitting T0 on the 5 training folds
of seed 0 reproduces the screening OOF exactly.

## 6. Permutation importance (seed 0, validation folds, 3 repeats)

| Group | Columns | medAPE increase (mean / sd over 15) | min-max |
|---|---:|---|---|
| Transfer model | 2 | 31.63 / 0.79 | 30.4-32.9 |
| Structured fields | 36 | 4.33 / 0.37 | 3.6-4.9 |
| TF-IDF / SVD | 20 | 3.65 / 0.37 | 3.1-4.3 |
| Target encoding | 5 | 1.59 / 0.25 | 1.1-2.0 |
| Coordinates | 6 | 1.41 / 0.37 | 0.7-2.1 |
| External prior | 19 | 1.14 / 0.14 | 0.95-1.43 |
| Regex flags | 23 | 0.37 / 0.14 | 0.15-0.61 |

Reliance, not marginal contribution: removing the transfer model (D → C) costs 0.40 point.

## 7. Error analysis (mean of the 3 seeds' OOF predictions)

| Group | n | medAPE | within ±20% | median bias |
|---|---:|---:|---:|---:|
| < 3 billion VND | 4,003 | 18.48 | 52.7 | +10.1% |
| 3-10 billion | 13,408 | 11.63 | 73.2 | +0.3% |
| > 10 billion | 4,916 | 17.71 | 55.4 | −10.0% |
| Price decile D1 / D10 | | 21.85 / 20.52 | | +15.8% / −12.6% |
| Hồ Chí Minh City | 16,638 | 12.87 | 68.7 | |
| Đà Nẵng | 1,330 | 13.06 | 66.8 | |
| Hà Nội | 1,997 | 16.94 | 56.6 | |
| Other provinces | 2,362 | 19.53 | 51.0 | |
| Alley house / villa, townhouse / street-front | 13,215 / 1,618 / 7,494 | 12.23 / 14.68 / 16.72 | | |
| Nhà Tốt / Alonhadat | 20,606 / 1,721 | 13.56 / 14.63 | | |
| Coordinate level: street / ward / district or worse | 19,257 / 3,039 / 31 | 13.18 / 17.41 / 16.11 | | |
| External overlap: matched / not matched | 2,527 / 19,800 | 10.81 / 14.05 | | |

External overlap along the steps (step-comparison configuration, seeds 0-2): all / matched / not matched — B 14.74 / 12.37 / 15.13;
C 14.57 / 11.85 / 14.95; D 14.17 / 11.34 / 14.60. The gain B → D on the not-matched listings (−0.53) is close to the gain
on all listings (−0.57).

## 8. Spatial residuals of step A (no model fitted)

| Neighbours | n | Correlation of residuals |
|---|---:|---:|
| 10 nearest, built coordinates | 22,296 | 0.125 |
| 10 nearest, own coordinates | 21,764 | 0.146 |
| Control: 10 random, same ward | 21,779 | 0.046 |
| Control: 10 random, same street | 14,114 | 0.083 |

## 9. Held-out test set (scored once)

`src/model/run_holdout.py`, run once on 08/12/2026 on the compute server (commit `5ac6aaa`; 380 s; 5 workers × 8
CatBoost threads, BLAS / OpenMP 8 threads), after a preflight of code, data, split, lookup tables and parameters
(`data/processed/qc/s2/final_run_logs/`). Outputs: `data/processed/qc/s2/final_test/`; walk-through with code and
outputs: `notebooks/07_evaluation.ipynb`. Nothing was tuned or changed after the test was scored. The test set (3,955
listings, 15% of the house groups) is another set of listings than the dev cross-validation, so dev CV and test numbers
are not paired.

### 9.1 Final model: 5-seed average and single seeds

| Model | medAPE | within ±10% | within ±20% | R² (log) | RMSE (log) | MAE (million VND) | median bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| **CatBoost-TE T0, mean of 5 seeds** | **13.49** | 39.2 | **67.2** | **0.895** | **0.2705** | 2,037 | −0.60% |
| seed 0 | 13.46 | 38.7 | 66.5 | 0.894 | 0.2724 | 2,066 | −0.35% |
| seed 1 | 13.79 | 38.7 | 66.9 | 0.894 | 0.2724 | 2,057 | −0.64% |
| seed 2 | 13.46 | 39.2 | 66.6 | 0.894 | 0.2716 | 2,041 | −0.75% |
| seed 3 | 13.35 | 38.6 | 67.1 | 0.893 | 0.2732 | 2,060 | −0.74% |
| seed 4 | 13.38 | 38.7 | 66.6 | 0.894 | 0.2718 | 2,030 | −0.38% |

The average is **not the best on every metric**: it has the best within ±20%, R² and log RMSE, but seeds 3 and 4 have
a slightly lower medAPE and seed 4 a lower MAE; averaging mainly makes the result stable. In money: MAE 2,037 million,
median absolute error 717 million, RMSE 10,474 million VND, R² on the price scale 0.709 (dominated by the most expensive
houses). Dev reference: 13.91% (cross-validation, mean of 3 seeds); no significance is claimed for the difference.

### 9.2 Error breakdown (5-seed average)

| Group | n | medAPE | within ±20% | median bias |
|---|---:|---:|---:|---:|
| Price decile D1 (cheapest) / D10 (most expensive) | 406 / 377 | 22.40 / 19.40 | 46.6 / 52.8 | +15.6% / −12.0% |
| Deciles D3-D8 | | 10.6-12.7 | | |
| < 3 billion VND / 3-10 / > 10 (actual price) | 678 / 2,436 / 841 | 17.14 / 11.53 / 16.76 | 54.4 / 73.7 / 58.5 | +9.6% / −0.4% / −9.9% |
| Hồ Chí Minh City / Đà Nẵng / Hà Nội / other provinces | 2,885 / 286 / 358 / 426 | 12.76 / 13.65 / 15.23 / 16.33 | 69.3 / 70.6 / 60.9 / 55.6 | |
| Alley house / street-front / villa, townhouse | 2,328 / 1,377 / 250 | 12.40 / 15.02 / 14.65 | 71.2 / 61.4 / 61.6 | |
| Nhà Tốt / Alonhadat | 3,635 / 320 | 13.47 / 13.92 | 67.1 / 68.4 | |
| Coordinate at street level / ward centroid | 3,419 / 533 | 13.04 / 16.23 | 68.7 / 57.4 | |

The pattern of the dev error analysis holds: cheap houses are over-predicted and expensive ones under-predicted
(regression towards the mean), errors are larger outside Hồ Chí Minh City and when the coordinate is only a ward
centroid. Provinces with a few test listings are listed in `final_test/test_breakdown.csv`; their numbers vary widely.

### 9.3 Price segments from the predicted price (cuts 3 and 10 billion VND)

Accuracy 0.880, macro-F1 0.861 (F1 low 0.843, middle 0.903, high 0.838), no listing two segments away (adjacent
accuracy 1.0). Confusion matrix (rows = actual segment < 3 / 3-10 / > 10; columns = predicted):
[[555, 123, 0], [83, 2228, 125], [0, 145, 696]].

### 9.4 Subgroups: external overlap and near-copies in dev

| Test listings | n | medAPE | within ±20% |
|---|---:|---:|---:|
| matched with an external listing (same street, same price, area within 2%) | 469 (11.9%) | 10.98 | 77.2 |
| not matched | 3,486 | 13.81 | 65.8 |
| with a near-copy in dev (same street, floors, bedrooms, area within 5%; price not used) | 420 (10.6%) | 10.94 | 76.2 |
| without a near-copy | 3,535 | 13.74 | 66.1 |
| **no external match and no near-copy detected** | 3,161 (79.9%) | **14.15** | 65.0 |

Listings with a detected match are predicted better. The same gap exists inside the dev cross-validation, where a
near-copy sits in another fold (10.89% against 14.36%), so it is not specific to the test split. A match does not prove
that two listings are the same house, and the absence of a detected match does not prove that a listing has no copy:
14.15% is the error on the listings **for which no match was detected**, not on a guaranteed leakage-free set
(`src/model_check/ext_overlap.py`, `leak_twins.py`).

### 9.5 Predictor and demo conditions

- **Prediction parity:** `src/model/predictor.py` (the 5 models and the serving state saved with them, applied to the
  raw fields of each listing) reproduces the run's predictions on all 3,955 test listings, max |log difference|
  3.55e-15 (threshold 1e-6; `predictor.py --check 3955`, recomputed in notebook 07).
- **Demo evaluation** (`predictor.py --demo-eval`, `final_test/demo_eval.csv`): with all fields medAPE 13.49%; with
  **only the fields of the demo form** (no usable area, depth, direction, furnishing, tick-boxes; source set to Nhà Tốt)
  **13.86%**, within ±20% 66.0%, R² 0.890. This is the test set scored under demo conditions, not a separate data set.

### 9.6 Reference: spread of asking prices of one house

Predicting each listing of a `house_group_id` group by the median price of the group's other listings gives 10.8% on
the 6,207 listings whose price differs from that median, and 5.9% on all 7,898 listings of groups with 2+ listings
(`src/model_check/noise_floor.py`, `qc/noise_floor.csv`). This only describes how much asking prices vary within groups
of near-duplicate listings; it is **not** a lower bound of the model error (a group can join two houses) and does not
decompose the model error.
