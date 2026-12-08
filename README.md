# Predicting asking prices of houses for sale in Vietnam

**Course:** Introduction to Data Science (IT4142E), Hanoi University of Science and Technology

---

> **Final pipeline (December 2026).** This README describes the data and the final pipeline of the project. Every
> number is labelled as **dev CV** (grouped cross-validation on the development set), **test** (the held-out test set,
> official evaluation run once on 08/12/2026 after the configuration was fixed) or **demo** (a post-hoc check of the
> fixed model on the same test set with the demo form's fields only). The method and how each
> part was chosen: [`docs/final_pipeline.md`](docs/final_pipeline.md).

## Summary

This project builds a data-science pipeline to **predict the asking price of residential houses in Vietnam** from the
information in a listing. We collected listings from two classified sites (Alonhadat, Nhà Tốt), cleaned and merged
them into one table, grouped re-posts of the same house, explored the data, built a model step by step on a
development set and kept a test set aside for one official evaluation after the configuration was fixed.

1. **Location is the dominant price factor:** it explains about 70% of the out-of-sample variance of log(price/m²)
   (EDA); next come the size of the building and the legal status.
2. **Final pipeline:** CatBoost with target encoding (CatBoost-TE), averaged over 5 seeds, on 111 features:
   structured fields, regex flags from the description, target encoding of the location down to street level, TF-IDF +
   SVD of the price-masked text, **coordinates built from the address**, an **external price prior** and a **transfer
   model** trained on 1.2 million external listings (`tinixai`, used as look-up tables and a separate model, never as
   training rows; prices used as listed).
3. **Development set** (22,327 listings, grouped 5-fold × 3 seeds): median absolute percentage error (medAPE) **13.91%**
   (seeds 14.04 / 13.83 / 13.87), within ±20% 65.1%, R² 0.886 on log price. Each feature step gains more than 0.1 point
   (15.20% → 14.74% → 14.57% → 14.17% with one fixed CatBoost-TE configuration).
4. **Held-out test set** (3,955 listings, 15% of the house groups, scored once): medAPE **13.49%**, within ±20%
   **67.2%**, R² **0.895** on log price (mean of the 5 seeds; single seeds 13.35-13.79%). Price segments (3 / 10 billion
   VND): accuracy 0.880, macro-F1 0.861. **Demo conditions** (only the form's fields): medAPE **13.86%**.
5. **Limitations:** the output is an asking price, not a transaction price; cheap houses are over-predicted (+15.6% in
   the cheapest tenth on test) and expensive ones under-predicted (−12.0% in the most expensive tenth); errors are larger
   outside Hồ Chí Minh City; listings with an external match or a near-copy in dev are predicted better (14.15% on the
   listings with no detected match).

---

## 1. Problem statement

**Statement.** Given a listing of a residential house for sale with its attributes (province, old district, ward,
street, house type, land area, dimensions, floors, rooms, road width, legal status, title and description), predict its
**asking price in VND**. The target is the price written in the listing, which is what the seller asks, **not the price
at which the house is sold**.

| | Content |
|---|---|
| Input (one listing) | address without house number (province, old district, new ward, street), property type, land area, floors, frontage, bedrooms, toilets, road width, legal status, title and description; optionally usable area, depth, direction, furnishing and the tick-boxes of the site |
| Output | predicted asking price (VND), price per m², the segment (below 3, 3-10, above 10 billion VND) and similar listings of the data |
| Unit of analysis | **one listing** (one house may have several listings; they are kept in one group for every split) |
| Scope | detached residential houses (alley houses, street-front houses, villas / townhouses) in the listings of 10-12/2026; apartments, land, offices and rentals are excluded |

**Formulation.** Listing *i* has features *x_i* and asking price *P_i*; the target is *y_i = log P_i*. A model *f* is
learnt on the development set to minimise Σ (y_i − f(x_i))², which approximates the relative error of the price. The
prediction is *P̂ = exp(f(x))*; the five seeds of the final model are averaged on the log scale. Main metric: **median
absolute percentage error**, median_i |P̂_i / P_i − 1|, reported with the share within ±10% / ±20%, R² on log price, MAPE
and money errors.

**Evaluation protocol.**
- **Held-out test set:** 15% of the house groups (`split_group`, `GroupShuffleSplit`, seed 2025). The configurations
  and hyper-parameters of the final pipeline were compared on dev only and the final ensemble was fitted on dev only;
  the official evaluation ran **once** after the configuration was frozen (`src/model/run_holdout.py`). The error
  analysis and the demo check reuse the same test set with the fixed model, and the model was not adjusted to them.
  The EDA, the pilot models and some feature design decisions used the full table (including listings later in the
  test set), and some feature metadata (category lists, missing-indicator columns, fallback centres) comes from the
  covariates of the full table, so the test set is not independent of every design decision.
- **Development set** (85%): every comparison, feature step and hyper-parameter uses 5 folds grouped by `split_group`,
  repeated with seeds 0, 1, 2 (15 folds), with metrics recomputed from the out-of-fold predictions. A step is kept only
  if it lowers the mean medAPE by **at least 0.1 point**; within 0.1 point the simpler option is kept.
- **Leakage rules:** price-derived columns and identifiers are never inputs; the target encoding is fitted on the
  training part of each fold and computed out-of-fold for the training rows; TF-IDF / SVD are fitted on the training
  rows; the external tables read only external prices; the text is price-masked before it is vectorised.

| Question | Answer |
|---|---|
| RQ1. How much of the price is decided by location? | about 70% of the out-of-sample variance of log(price/m²) (EDA) |
| RQ2. How do size and legal status act once location is fixed? | price-area elasticity about 0.5; more floors and clear legal status raise the price; orientation ≈ 0 (EDA) |
| RQ3. Which model predicts well, and what improves it? | gradient boosting (XGBoost 15.34%, CatBoost-TE 15.28% on the step-A features, on a par) against 18.8% for the linear models; coordinates −0.46 point, external price prior −0.17, transfer model −0.40 (dev CV); final model on the test set 13.49% (demo conditions 13.86%) |
| RQ4. Does time matter? | within our 7-8 weeks of listings: no trend of the price residual with the posting date (Spearman 0.005, EDA Q8); training on older listings and predicting the newest ones gives medAPE 15.4% against 14.7% for a random split, adding the posting date lowers it by only 0.08 point (15.31% vs 15.39%) in this one split, below the 0.1-point rule and not evidence of a stable benefit (EDA Q9b). The final pipeline uses no posting-date feature. Limits: short span; Nhà Tốt's date may be the latest refresh of the ad; nothing is concluded about long-term effects of time on prices |

The EDA answers use the same data as the exploration, so they are exploratory evidence, not an independent test.

---

## 2. Data

### 2.1 Sources and collection
- **Alonhadat** (alonhadat.com.vn): collected from HTML (Selenium and requests).
- **Nhà Tốt / Chợ Tốt** (nhatot.com): public endpoint `gateway.chotot.com/v1/public/ad-listing`, pause ≥ 3 seconds
  between requests, no seller identifiers collected.

We collected 2,211 Alonhadat house listings and 24,705 Nhà Tốt listings (raw). The posting date of 99% of the Nhà Tốt
listings is between 02/11 and 05/12/2026, and 99.5% of the Alonhadat ones between 11/2026 and 12/2026. The Nhà Tốt
crawl keeps **the property's coordinates** and is sliced by district (`--area-v2`, one API query serves only its first
20,000 results); the Alonhadat crawler filters house types at crawl time.

### 2.2 Cleaning and integration
After cleaning, 2,170 and 24,241 listings remain; after merging and removing 129 duplicates across the two sources
there are **26,282 listings × 77 columns** (Nhà Tốt 24,241, Alonhadat 2,041), 27 provinces/cities and 646 wards, **74%
in Hồ Chí Minh City**. Principles: English column names with units, categorical values kept in Vietnamese; prices
converted to numeric VND; addresses split into province, old district, ward, street; **empty is not zero**; houses only;
hard thresholds (price ≥ 100 million, area 10-5,000 m², price/m² 1 million - 2 billion), outliers flagged, not deleted;
23 `txt_*` flags extracted from the description by rules. Listings of the same house get a `house_group_id`
(notebook 03); the last cleaning step (`src/clean/house_groups.py`) joins re-posts whose numbers differ slightly into
`split_group` (20,343 groups), which every split uses. Details:
[`docs/cleaning_integration_report.md`](docs/cleaning_integration_report.md); data dictionary:
[`data/processed/data_dictionary.csv`](data/processed/data_dictionary.csv).

### 2.3 Privacy
The original descriptions contain seller phone numbers, so **raw data is not pushed to Git**; the cleaned data has phone
numbers masked, but the descriptions are still text written by the posters, so the repository must stay private.

### 2.4 External data
- **`tinixai/vietnam-real-estates`** (Hugging Face, 06/2025-03/2026, 1.2 million house listings after our thresholds):
  the **external price prior** (19 columns: log(price/m²) statistics and typical attributes per street and district, by street-front /
  alley; `src/model/tables/external_prices.py`) and the **transfer model** (LightGBM trained on the external listings
  alone; `src/model/tables/external_model.py`). Prices are used as listed. They enter the final pipeline only as
  features of our listings, never as training rows (other source, 8-17 months older, no descriptions, old wards).
- **`QuangHoDev/removed_outliers_data`, `QuangHoDev/go-vap-data`** (Hugging Face, Hồ Chí Minh City listings with
  coordinates): 622 median street coordinates from 16,380 listings (`data/external/street_coords_ext.csv`, built by
  `src/model/tables/external_coords.py`), one of the sources of the built coordinates. The same script writes
  `ext_listings_coords.csv`, which the final pipeline does not read; it is kept only to validate the manifests of the stored dev runs
  (they record its hash and the validators compare it with the current file).

Old / new addresses, the shared spatial key and the integration rules: [`docs/external_data.md`](docs/external_data.md).

### 2.5 Old and new addresses
From 07/2025 Vietnam merged 63 provinces into 34 and abolished the district level. Our data has the **new province and
ward** and still keeps the **old district**; the external sources use **old** addresses. The common spatial key is
**new province | normalised old district** (with Quận 2, Quận 9 and Thủ Đức merged into "Thủ Đức"). Wards are not used across sources.

### 2.6 Coordinates of the listings
The Nhà Tốt API returns the property's coordinates; Alonhadat has only a text address, geocoded with OpenStreetMap and
kept only when it agrees with Nhà Tốt points on the same street (`street_verified`) or district (`district_plausible`).
Columns: `latitude`, `longitude`, `geo_source`, `geo_quality`, `osm_id`. Coverage: Nhà Tốt 99.98%, Alonhadat 67.4%.
These **own coordinates** were compared with the **coordinates built from the address** (section 4.2); the final pipeline uses the
built ones.

---

## 3. Method

### 3.1 Quality checks and data exploration
Notebook 04 checks missingness by source, unticked fields against the description, price/m² between the sources,
distribution tails and duplicates. Notebook 05 answers 9 questions: price distribution, price vs area, location, house
attributes, description flags, correlations, missing values, time, and the choice of model family (with exploratory
pilot models, not the final pipeline).

### 3.2 The final pipeline

| Block | Columns | Built by |
|---|---:|---|
| Structured fields: log area, dimensions, floors, rooms, road width, missing indicators, tick-boxes, 8 categorical codes | 36 | `features.base_table` |
| Regex flags from the description (`txt_*`) | 23 | cleaning (`src/clean/text_features.py`) |
| Target encoding of log(price/m²): province, district, ward, street, street within district, with shrinkage to the parent level; out-of-fold for training rows | 5 | `features.FeatureBuilder` |
| TF-IDF (1-2-grams) + TruncatedSVD(20) of title + description with every money expression masked, fitted on the training rows | 20 | `text_model.TextFeature` |
| External price prior (log price/m² statistics of all external listings per district and street, typical street attributes, statistics by street-front / alley, shrunk street value and street premium) | 19 | `tables/external_prices.py` → `ext_prior.csv` |
| Transfer model (`ext_model_z`, `ext_model_price_log`) | 2 | `tables/external_model.py` → `ext_model.csv` |
| Coordinates built from the address: lat, lon, distance to the city centre, two 45° rotations, `geo_level` | 6 | `extra.old_coords` (Nominatim, OSM extract, external street centroids, ward centroid) |
| **Total** | **111** | `extra.build_mats` |

**Learner:** CatBoost with the 8 categorical codes as `cat_features`, RMSE on log price, parameters **T0** (depth 10,
learning rate 0.03, l2 1, 3,000 trees, random strength 1). **Final model:** fitted on all dev rows with seeds 0-4; the
test prediction is the mean of the 5 seeds on the log scale. Configuration: [`config/s2.json`](config/s2.json).

**How it was chosen** (dev only; details and parameter provenance in [`docs/final_pipeline.md`](docs/final_pipeline.md)):
1. Model comparison on the step-A features (7 methods; baseline parameters fixed beforehand in `config/s2.json`, **not
   tuned** on these features).
2. Model improvements: feature steps A → B → C → D with one fixed CatBoost-TE configuration, each kept with more than
   0.1 point gain.
3. Three coordinate options compared (none / own / built).
4. Hyper-parameter tuning of CatBoost-TE on dev (10 settings around the predefined T0, rule fixed beforehand: keep T0
   within 0.1 point of the best).
5. Diagnostics: final CV, permutation importance, error analysis, external overlap, spatial residuals.

---

## 4. Results

### 4.1 Data exploration

| Finding | Figures |
|---|---|
| Price is strongly right-skewed | skewness 15.3 → 0.34 after log; median 5.9 billion VND |
| Location is the number one factor | explains ≈ 70% of out-of-sample variance of log(price/m²); old district ≈ ward |
| Area | price-area elasticity ≈ 0.53 (0.39 / 0.44 / 0.79 by house type) |
| Number of floors | 1 → 6+ floors: −32% → +68% price (province, house type and area fixed) |
| Legal status | "Sổ chung / công chứng vi bằng" is 64% lower than sổ hồng/đỏ |
| House orientation | effect ≈ 0 |
| Gap between the two sources | Alonhadat price/m² is 1.36 times that of Nhà Tốt (pooled), 1.14 times within the same ward × house type (notebook 04, `qc/D1b_ratio_same_ward_type.csv`) |

### 4.2 Development set (dev CV)

All numbers: grouped 5-fold × seeds 0-2, medAPE recomputed from the OOF predictions; walk-through in
`notebooks/06_modeling.ipynb`, stored runs in `data/processed/qc/s2/`, all tables in
[`docs/model_results.md`](docs/model_results.md).

**Model comparison** (step-A features, 84 columns; baseline parameters fixed beforehand in `config/s2.json`, not tuned
on these features):

| Method | medAPE | vs step A | Folds worse / better |
|---|---:|---:|---|
| Baseline: district price/m² × area | 26.44% | +11.25 | 15 / 0 |
| OLS | 18.78% | +3.59 | 15 / 0 |
| Ridge | 18.75% | +3.56 | 15 / 0 |
| Decision tree | 21.11% | +5.92 | 15 / 0 |
| Random forest | 16.19% | +0.99 | 15 / 0 |
| XGBoost | 15.34% | +0.14 | 11 / 4 |
| CatBoost-TE (baseline parameters) | 15.28% | +0.09 | 7 / 8 |
| *Step A (CatBoost-TE, step-comparison configuration)* | *15.20%* | | |

XGBoost and CatBoost-TE are on a par (8 / 15 folds); CatBoost-TE is kept as the learner.

**Feature steps** (CatBoost-TE with one fixed configuration: depth 8, learning rate 0.05, l2 1, 1,000 trees):

| Step | Columns | medAPE | vs previous | Folds better |
|---|---:|---:|---:|---|
| A: structured + regex flags + target encoding + TF-IDF/SVD | 84 | 15.20% | | |
| B: + coordinates built from the address | 90 | 14.74% | −0.46 | 13 / 15 |
| C: + external price prior | 109 | 14.57% | −0.17 | 12 / 15 |
| D: + transfer model (= **final pipeline**) | 111 | 14.17% | −0.40 | 14 / 15 |

**Coordinate options** (on top of step A): none 15.20%; the listing's own coordinates 14.80% (−0.40, 15 / 15 folds);
built from the address 14.74% (−0.46, 13 / 15). Built vs own: −0.06 point (11 / 15 folds), below the 0.1-point
threshold: the built coordinates are kept because they are not worse, fewer listings lack a point (31 vs 563) and the
demo can build them from a typed address exactly as in training.

**Tuning of CatBoost-TE:** the best 3-seed mean (T5, depth 8, 13.87%) is 0.04 point below T0 (13.91%), within the rule:
**T0 kept**.

**Final cross-validation (T0 on the 111 features):** medAPE **13.91%** (sd 0.11 over seeds), within ±10% 37.7%, within ±20% 65.1%,
R² 0.886, MAE 2,199 million VND. The mean of the 3 seeds' OOF predictions per listing gives 13.65% (not the number of
the final 5-seed model, which exists only on the test set).

**Error analysis (dev, OOF):** < 3 billion 18.5% (bias +10%), 3-10 billion 11.6%, > 10 billion 17.7% (bias −10%);
Hồ Chí Minh City 12.9%, Đà Nẵng 13.1%, Hà Nội 16.9%, other provinces 19.5%; alley houses 12.2%, villas / townhouses
14.7%, street-front houses 16.7%. Permutation importance is dominated by the transfer model (it is close to a full price
estimate), while removing it costs only 0.40 point.

### 4.3 Held-out test set

Scored once on 08/12/2026 (`run_holdout.py`, commit `5ac6aaa`, 380 s on the compute server; outputs in
`data/processed/qc/s2/final_test/`, walk-through in `notebooks/07_evaluation.ipynb`, all tables in
[`docs/model_results.md`](docs/model_results.md), section 9). Nothing was tuned or changed after the test.

| | medAPE | within ±20% | R² (log) |
|---|---:|---:|---:|
| Dev CV (T0, mean of 3 seeds) | 13.91% | 65.1% | 0.886 |
| **Test, mean of 5 seeds** | **13.49%** | **67.2%** | **0.895** |
| Test, single seeds 0-4 | 13.35-13.79% | 66.5-67.1% | 0.893-0.894 |
| Demo conditions (test, form fields only) | 13.86% | 66.0% | 0.890 |

The 5-seed average is not the best on every metric (two single seeds have a slightly lower medAPE); it is the most
stable. Errors by group follow the dev pattern: price decile D1 22.4% (bias +15.6%), D10 19.4% (−12.0%); Hồ Chí Minh
City 12.8%, Hà Nội 15.2%, other provinces 16.3%. Price segments: accuracy 0.880, macro-F1 0.861, no listing two segments
away. Test listings matched with an external listing (11.9%) or with a near-copy in dev (10.6%) are predicted better
(about 11%); on the listings with no detected match the error is 14.15%, which is not a guarantee of a leakage-free
subset. The predictor reproduces the final model on every test listing (max |log difference| 3.55e-15). For reference,
within near-duplicate groups the median-price reference gives 10.8% on the 6,207 listings whose price differs from the
group median (5.9% on all 7,898); this describes the data, not a minimum error.

---

## 5. Limitations

- **Asking prices, not transaction prices**; the model learns what sellers ask in 10-12/2026.
- **Price extremes:** the cheapest tenth is over-predicted (dev +16%, test +15.6%) and the most expensive tenth
  under-predicted (dev −13%, test −12.0%) (regression towards the mean).
- **Demo conditions:** with only the form's fields the test error rises from 13.49% to 13.86%.
- **Time:** the posting date is not a feature (7-8 weeks of data, no trend found, no stable gain in a time-forward
  test); this does not show that time has no effect on house prices.
- **Thin data outside Hồ Chí Minh City:** about 8 weeks of listings, 74% Hồ Chí Minh City; Hà Nội and the small
  provinces are less reliable.
- **Model comparison at reference parameters:** the baselines use parameters fixed beforehand and were not tuned on
  these features.
- **Test set not independent of every decision:** EDA, pilot models, some feature design decisions and some feature
  metadata used the full table (see the evaluation protocol above); the size of this effect was not measured.
- **CV after tuning on the same dev folds** may be slightly optimistic; the tuning candidates differ by less than the
  seed-to-seed spread.
- **External data:** 8-17 months older than ours and used as listed; a street whose price moved since keeps an outdated
  level. About 11% of our listings match an external listing (same street, price, area within 2%) against 7.3-7.5% for
  placebo copies, so a few may be the same house; on dev the external data helps the not-matched listings as much as the
  others.
- **The two sources do not share the same price level**; the model keeps the `source` column (the demo sets Nhà Tốt).
- **Built coordinates are street centroids** (no house numbers), so many listings share a point.
- Rule-based extraction from the description has errors; the rental-income parser can read a sale price as a rent, so
  rental income is not a feature.

## 6. Future work

1. More data on very cheap / very expensive houses and outside Hồ Chí Minh City.
2. Remove the external listings that match our listings from the external tables (decided on dev) and re-measure.
3. Per-prediction explanations in the demo.
4. Periodic collection with the first posting date before modelling time.

---

## 7. Project structure and how to run

```
.
├── app.py                    Streamlit demo (listing form → price, segment, similar listings)
├── config/s2.json            the final pipeline's configuration (features, parameters, seeds) with sources
├── data/
│   ├── raw/                  original crawled data (not on Git: contains phone numbers)
│   ├── processed/            cleaned merged table, data dictionary, external look-up tables (ext_prior*, ext_model*)
│   │   └── qc/               quality / EDA tables, the split (model_split.csv); qc/s2/ = stored dev runs and the test
│   └── external/             geocode caches, OSM streets, external street centroids; hf/ (not on Git)
├── notebooks/                01 clean Alonhadat · 02 clean Nhà Tốt · 03 merge · 04 quality checks · 05 EDA ·
│                             06 dev results (read-only) · 07 test evaluation
├── src/
│   ├── collect/              crawlers (Nhà Tốt API, Alonhadat) and append_new_nhatot.py (merge a district re-crawl)
│   ├── clean/                parsing, normalisation, text extraction; add_extra_fields.py; house_groups.py (split_group)
│   ├── external/             address key (old/new), Hugging Face download, Alonhadat geocoding
│   ├── model/                data (split, folds) · features · text_model · extra (external tables, coordinates,
│   │   │                     build_mats) · models / models_linear_tree / models_boosting · evaluate
│   │   ├── run_ablation.py   dev runs: steps A-D, B_own, method comparison
│   │   ├── run_tune.py       local tuning of CatBoost-TE (fit / select / choose)
│   │   ├── run_diag_s2.py    dev diagnostics (refit, permutation importance, error analysis)
│   │   ├── ablation_report.py  check and paired summary of one run
│   │   ├── run_holdout.py    final training (5 seeds) and the one test evaluation
│   │   ├── predictor.py      features + prediction for new listings (used by app.py)
│   │   └── tables/           look-up tables: external_prices · external_model · geocode · osm_streets · external_coords
│   └── model_check/          field EDA, coordinate audit, spatial residuals, external overlap,
│                             near-copies, noise reference
├── tests/                    unit / regression tests on synthetic data (python -m unittest discover -s tests)
└── docs/                     report, final-pipeline decisions, results, cleaning report, external data note, figures
```

**Installation** (Python 3.10):
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Transfer-model artifacts** (fixed; not rebuilt). The LightGBM booster is in the repository as
`data/processed/ext_model.txt.gz` (deterministic `gzip -9 -n` of the 70 MB `ext_model.txt`, which is not on Git); the
predictor reads the `.gz` directly. `data/processed/ext_model_artifacts.sha256` lists the SHA-256 of the booster text,
its `.gz` copy, the join table `ext_model.csv`, the two encoding tables, `ext_model_meta.json` and the price-prior
tables. Check after cloning:
`python src/model/predictor.py --verify-artifacts` (or `cd data/processed && sha256sum -c --ignore-missing
ext_model_artifacts.sha256`). Do **not** run `src/model/tables/external_model.py` to obtain the booster: it refuses to
overwrite the existing `ext_model.csv` (so that a new booster can never be mixed with the join table of the repository), and a
rebuild would be a different model.

**Final model** (`data/processed/model_final_s2.joblib`, 74 MB: the 5 fitted models and the serving state of the same
fit; trained once from commit `5ac6aaa`). It is in the repository as two parts below GitHub's 50 MB warning size. To
use it after cloning (no retraining):
```bash
cat data/processed/model_final_s2.joblib.part00 data/processed/model_final_s2.joblib.part01 > data/processed/model_final_s2.joblib
(cd data/processed && sha256sum -c model_final_s2.sha256)   # the joblib file and both parts
python src/model/predictor.py --verify-artifacts         # transfer-model files
streamlit run app.py                                     # demo
```
The md5 of the joblib file is also recorded in `data/processed/qc/s2/final_test/manifest.json` (`model_file_md5`).

**Raw data and reproducibility.** Notebooks 01 and 02, 04 (cell 1) and 05 (one cell of Q9b) read the raw crawl
(`data/raw/alonhadat_raw.csv`, 2,211 listings; `data/raw/nhatot_raw.csv`, 24,705 listings). It is **not in the
repository** because the descriptions hold sellers' phone numbers; it is kept by the team and must never be committed.
With the two files in `data/raw/` (check: `cd data && sha256sum -c raw.sha256`), running notebooks 01 → 03, then
`python src/clean/add_extra_fields.py` and `python src/clean/house_groups.py`, then notebooks 04 and 05, rebuilds
`alonhadat_clean.csv`, `nhatot_clean.csv` and `housing_merged.csv` (26,282 × 77) with the same rows, order and values
as the files in `data/processed/` (checked on 08/12/2026). The only differences: 21 descriptions keep their line breaks
as `\r\n` where the stored files have `\n`, two column types of the data dictionary read int64 instead of int32, and
two distance columns of `qc/geo_alonhadat_check.csv` differ in the last bit (≤ 4e-16). The cleaning, merge and
house-group logs and the QC tables of notebook 04 are identical; notebook 05 reproduces its outputs (tables equal to
1e-12). Notebooks 03, 06 and 07 and every script of the table below run from the processed data in the repository.

**Official pipeline** (from the project root; `--n-jobs 8 --threads-per-fit 5` on a 40-core machine, `--n-jobs 1` on
a laptop):

| Step | Command | Output |
|---|---|---|
| Cleaning, merge, groups | notebooks `01`-`03` → `python src/clean/add_extra_fields.py` → `python src/clean/house_groups.py` → notebooks `04`, `05` | `housing_merged.csv` (01-02 need the raw crawl) |
| Look-up tables (on Git; rebuild only if needed) | `python src/external/download_hf.py` → `python src/model/tables/external_prices.py` → `external_model.py` → `geocode.py` (Nominatim, 1 request/s) → `osm_streets.py` (Geofabrik `vietnam-latest.osm.pbf` in `data/external/osm/`) → `external_coords.py` | `ext_prior*.csv`, `ext_model*`, `geocode_*.csv`, `osm_streets.csv`, `street_coords_ext.csv` |
| Steps A-D, coordinates, method comparison | `python src/model/run_ablation.py --out data/processed/qc/s2/<new dir> --configs A,B,B_own,S4,S2` (method comparison: `--configs A,M_base,M_ols,M_ridge,M_dtree,M_rf,M_xgb,M_cat_te`) | `results.csv`, `folds.csv`, `oof/`, `manifest.json` |
| Local tuning | `python src/model/run_tune.py --mode fit --settings T0,…,T9 --seeds 0 --out …/tune_screen` → `--mode select` → `--mode fit --seeds 1 2` (candidates) → `--mode choose` | `tune_chosen.json` |
| Diagnostics | `python src/model/run_diag_s2.py --mode fit …` → `--mode analyze …` | `diag/`, `diag_analysis/` |
| **Final training + test (once)** | `python src/model/run_holdout.py --n-jobs 5 --threads-per-fit 8` (stops before any fit if a lookup file is missing) | `qc/s2/final_test/`, `model_final_s2.joblib` (not on Git): the 5 models **and** the serving state of the same fit (target-encoding tables, fitted TF-IDF + SVD, categories, schema, SHA-256 of the lookup files) |
| Checks after the test | `python src/model_check/ext_overlap.py` → `leak_twins.py` → `noise_floor.py` | `final_test/test_subgroups.csv`, `qc/s2/leak_twins.csv` |
| Demo | `python src/model/predictor.py --check 200` (fails above 1e-6 in log price) → `--demo-eval` → `streamlit run app.py` | `final_test/demo_eval.csv` |
| Tests | `python -m unittest discover -s tests` | 66 tests, including 1 documented expected failure (rental-income parser, T09) |

`python src/model/predictor.py --check-dev 1000` checks, without any model or test row, that the predictor applying the
serving state made by `run_holdout`'s own code (fitted on dev rows only) reproduces the 111 columns of `build_mats` on
1,000 held-out dev rows, including the transfer model read from the `.gz` booster; it fails above 1e-9. The predictor
fits nothing: it loads `model_final_s2.joblib` and refuses to start if a lookup file differs from the one recorded.

---

## 8. Documents, data sources and licences

**Project documents**
- [`docs/final_pipeline.md`](docs/final_pipeline.md): decisions of the final pipeline, parameter provenance, how they
  were selected, limitations.
- [`docs/model_results.md`](docs/model_results.md): the result tables (dev CV, held-out test, demo conditions).
- [`docs/cleaning_integration_report.md`](docs/cleaning_integration_report.md): cleaning and integration report.
- [`docs/external_data.md`](docs/external_data.md): external sources, old/new addresses, integration rules.
- [`data/processed/qc/s2/README.md`](data/processed/qc/s2/README.md): the stored dev runs.
- Written report: being finalised; it will be added to `docs/` when approved.

**Data sources and licences** (checked on 08/12/2026 from the Hugging Face metadata):

| Source | Used for | Licence |
|---|---|---|
| Alonhadat, Nhà Tốt / Chợ Tốt (public API) | our own listings | terms of use not checked; no seller data kept; raw data not published |
| `tinixai/vietnam-real-estates` (Hugging Face) | external price prior and transfer model | **CC BY-NC 4.0**: non-commercial use with attribution |
| `QuangHoDev/removed_outliers_data`, `QuangHoDev/go-vap-data` (Hugging Face) | external street centroids, one source of the built coordinates | **no licence declared** |
| OpenStreetMap (Nominatim, Geofabrik extract) | built coordinates | © OpenStreetMap contributors, **ODbL** |

Data without a declared licence is used for study only and should not be redistributed; the repository must stay
private.

**Libraries.** pandas, numpy, scipy, scikit-learn, xgboost, lightgbm, catboost, pyarrow, matplotlib, requests,
BeautifulSoup4, Selenium, streamlit, nbclient / nbformat / ipykernel (see `requirements.txt`).
