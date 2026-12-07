# Predicting asking prices of houses for sale in Vietnam

**Course:** Introduction to Data Science (IT4142E), Hanoi University of Science and Technology

---

> **Branch `model-round3`, data version 2 (December 2026).** Everything in this README describes **data version 2** (26282 listings × 76 columns, Nhà Tốt re-crawled with the property's coordinates) and **round 3** of the modelling, which redid every modelling step on that data (decision log D95-D108). Rounds 1 and 2 (29/11/2026) ran on data version 1 (23139 listings) with another test set; their numbers (test median APE 14.1% and 12.5%) are history and are **not comparable** with the numbers below. Their result files are in `data/processed/qc/v1/` and in commit `845c8af` (branch `model-round2`).

## Summary

This project builds a data-science pipeline to **predict the asking price of residential houses in Vietnam** from the information in a listing. We collected listings from two classified sites (Alonhadat, Nhà Tốt), cleaned and merged them into one table, grouped re-posts of the same house, explored the data to decide how to model, built a baseline, analysed its weak points, improved it with two kinds of information it did not have (**coordinates** and **market prices from a large external data set**), and evaluated the final model **once on a held-out test set**. Main results:

1. **Location is the dominant price factor:** it explains about 70% of the out-of-sample variance of log(price/m²); next come the size of the building and the legal status.
2. **Final model:** CatBoost with target encoding, averaged over 5 seeds (a homogeneous ensemble), on location encodings down to street level, flags and TF-IDF features of the description, **external street price levels** (1.22 million `tinixai` listings used as look-up tables and a transfer model, never as training rows) and **coordinates built from the address** with the prices of the nearest listings.
3. **Held-out test set** (3955 listings, 15% of the house groups, scored once): **median absolute percentage error 12.69%**, 68.8% of the listings within ±20%, R² = 0.898 on log price. Without the 11.9% of test listings that match an external listing: 12.97%; without the listings that have a near-copy in the dev set: 13.09%. With only the fields of the demo form: 13.03%.
4. **Limitations stated with the numbers:** cheap houses are over-predicted (+15% in the cheapest tenth) and expensive ones under-predicted (−11% in the most expensive tenth); the calibrated 80% interval covers 83.9% but is wide (median width 91% of the price) and covers only 66-70% at the price extremes; the output is an asking price, not a transaction price.
5. **Time factor** (exploratory survey on about 1.6 million additional listings, 2023-2026): the area-controlled price rose clearly in Hà Nội (+14.1% in 9 months), less in Hồ Chí Minh City (+4.9%); a time adjustment removes the bias of a forward-in-time test but hardly improves per-house accuracy.

Full report: [`docs/HousePricePrediction_Group3.docx`](docs/HousePricePrediction_Group3.docx). Decision log (108 decisions with reasons; D95-D108 = round 3 on data version 2): [`docs/decision_log.md`](docs/decision_log.md). All modelling tables: [`docs/model_results.md`](docs/model_results.md).

---

## 1. Problem statement

**Statement.** Given a listing of a residential house for sale with its attributes (province, old district, ward, street, house type, land area, dimensions, floors, rooms, road width, legal status, title and description), predict its **asking price in VND**. The target is the price written in the listing, which is what the seller asks, **not the price at which the house is sold**.

**Input / output.**

| | Content |
|---|---|
| Input (one listing) | address without house number (province, old district, new ward, street), property type, land area, floors, frontage, bedrooms, toilets, road width, legal status, title and description; optionally usable area, depth, direction, furnishing and the tick-boxes of the site |
| Output | predicted asking price (VND), an 80% prediction interval, the segment (below 3, 3-10, above 10 billion VND) and similar listings of the data |
| Unit of analysis | **one listing** (one house may have several listings; they are kept in one group for every split) |
| Scope | detached residential houses (alley houses, street-front houses, villas / townhouses) in the listings of 10-12/2026; apartments, land, offices and rentals are excluded |

**Mathematical formulation.** Listing *i* has features *x_i* and asking price *P_i*; the target is *y_i = log P_i*. A model *f* is learnt on the development set *D* to minimise the squared error on the log scale, Σ (y_i − f(x_i))², which approximates the relative error of the price. The prediction is *P̂ = exp(f(x))*; the five seeds of the final model are averaged on the log scale. The main metric is the **median absolute percentage error**, median_i |P̂_i / P_i − 1|, reported with the share within ±20% and ±10%, R² on log price, MAPE and money errors. Listings are grouped by house (`split_group`, *g_i*); every split keeps a group on one side.

**Evaluation protocol.**
- **Held-out test set:** 15% of the house groups (`GroupShuffleSplit`, seed 2025), split off before any modelling decision and scored **once** after the configuration was frozen.
- **Development set** (85%): every comparison, feature step, hyper-parameter, threshold and interval calibration uses `GroupKFold(5)` by `split_group`, repeated with 3 seeds (15 folds). A step is kept only if it lowers the mean median APE by **at least 0.1 point**; among options within 0.1 point of the best, the simplest is chosen.
- **Leakage rules:** columns derived from the price and identifiers are never inputs; every target-based feature (target encodings, text ridge, nearest-neighbour prices) is fitted on the training part of each fold and computed out-of-fold for the training rows; the external tables read only external prices.

**Research questions.**

| Question | Answer (data version 2) |
|---|---|
| RQ1. How much of the price is decided by location? | about 70% of the out-of-sample variance of log(price/m²) (EDA) |
| RQ2. How do size and legal status act once location is fixed? | price-area elasticity about 0.5; more floors and clear legal status raise the price; orientation ≈ 0 (EDA) |
| RQ3. Which model predicts well, and what improves it? | gradient boosting with target encoding (15.7% on the comparison features); text +0.68 point; external prices +0.87; built coordinates +0.21 on top of the external prices; final 12.69% on the test set |
| RQ4. Does time matter? | within our 8 weeks no; over 06/2025-03/2026 the price level moved (Hà Nội +1.5% per month), handled only for the external data (shift to 03/2026) |

The EDA answers use the same data as the exploration, so they are exploratory evidence, not an independent test.

---

## 2. Data

### 2.1 Sources and collection
- **Alonhadat** (alonhadat.com.vn): collected from HTML (Selenium and requests).
- **Nhà Tốt / Chợ Tốt** (nhatot.com): public endpoint `gateway.chotot.com/v1/public/ad-listing`, pause ≥ 3 seconds between requests, no seller identifiers collected.

We collected 2211 Alonhadat house listings and 24705 Nhà Tốt listings (raw). The listings are recent: the posting date of 99% of Nhà Tốt listings is between 02/11 and 05/12/2026, and 99.5% of the Alonhadat ones between 11/2026 and 12/2026. Version 2 of the data (December 2026) differs from the first crawl in four ways: (1) Nhà Tốt was crawled again **with the property's coordinates** (the first crawl had dropped them); (2) the crawl was **sliced by district** (`--area-v2`) because one API query serves only its first 20000 results; (3) the Alonhadat crawler **filters house types at crawl time**; (4) Alonhadat was topped up with 100 listings after a rate limit (HTTP 429) was waited out in a visible Chrome window.

### 2.2 Cleaning and integration
After cleaning, 2170 and 24241 listings remain; after merging and removing 129 duplicates across the two sources, there are **26282 listings × 76 columns** (Nhà Tốt 24241, Alonhadat 2041), covering 27 provinces/cities and 646 wards/communes, with **74% in Hồ Chí Minh City**. Main principles:

- **English column names with units** (`price_vnd`, `land_area_m2`…); **categorical values kept in Vietnamese** as on the source sites.
- Prices converted to numeric VND (tỷ, triệu, triệu/m², the typo "tỷ/m²"); price/m² added with the same formula for both sources.
- Addresses split into province, old district, ward, street; Unicode and tone marks normalised.
- **Empty is not zero:** an unticked "check" field is missing, not 0; unknown legal status is left empty.
- **Houses only, filtered at crawl time:** the Alonhadat crawler reads the site's property-type field and never saves apartments, land, offices, hotels or boarding houses (Nhà Tốt is already restricted to the house category by the API query). Rental/transfer listings are removed in cleaning; hard thresholds (price ≥ 100 million, area 10-5000 m², price/m² 1 million - 2 billion). Outliers are **flagged, not deleted**.
- Rule-based extraction from the description: 23 `txt_*` flags (near a market, car access, corner house…), rental income, filling missing values from text. Only flags with a real signal are kept (checked with residual analysis).
- Listings of the same house get a `house_group_id` (21276 groups, notebook 03); the last cleaning step (`src/clean/house_groups.py`) also joins re-posts whose numbers differ slightly (same street and price with the area within 5% and the same floors, the same description, or the same point, price and area) into `split_group` (20343 groups), which every data split uses (D96).

Data dictionary: [`data/processed/data_dictionary.csv`](data/processed/data_dictionary.csv).

### 2.3 Privacy
The original descriptions contain seller phone numbers, so **raw data is not pushed to Git**; the cleaned data has phone numbers masked, but the descriptions are still text written by the posters, so the repository should stay private.

### 2.4 External data for the time analysis
Our own crawl spans only about 8 weeks (59 days), so to study the time factor we added existing sources (the lecturer allowed using additional existing data as support):

| Source | Period | Size after cleaning |
|---|---|---:|
| `tinixai/vietnam-real-estates` (Hugging Face) | 06/2025 - 03/2026, continuous | 1330800 |
| `MikeGreen2710/s1` (Hugging Face) | 02/2023 - 04/2024 | 226309 |
| Kaggle *Vietnam Housing Dataset 2024* | 2024, month unknown | 30223 |
| `crawl_data.csv` (Hồ Chí Minh City) | 09/2022 - 12/2023 | 5850 |
| `HousePricingHCM.csv` | daily series 2017 - 06/2022, Districts 1-9 | used only as a reference index |

External data is **not mixed in as training rows** of the main model because it comes from different sources, is shifted in time, lacks half of the columns and is 53 times larger (year would be confounded with source and area; decision trees do not extrapolate in time). In the modelling, the `tinixai` set is used differently: as a **look-up table of price levels per street** and as a transfer model trained separately on the external data, both serving as input features for our listings (section 3.3, D79, D100). Two periods, **05/2024-05/2025** and **04-10/2026**, have no per-listing data in the public sources we found.

### 2.5 Old and new addresses
From 07/2025 Vietnam merged 63 provinces into 34 and abolished the district level (Resolution 202/2025/QH15). Our crawled data has the **new province and ward** but still keeps the **old district**; the external sources (including listings after 07/2025) all use **old** addresses. The common spatial key is **new province | normalised old district**, with a 63→34 mapping table and the merge of Quận 2, Quận 9 and Thủ Đức into "Thủ Đức" (merged since 2021). The key matches 98.7-100% across sources. **Wards are not used across periods** because there is no official old → new ward table in the project. (In the Nhà Tốt data itself every one of the 1383 old wards is assigned to exactly one new ward, so the relation is many-to-one there and a table could be built from the data; this was not done, D94.) Details: [`docs/external_data_and_time.md`](docs/external_data_and_time.md) (external data and time analysis note).

### 2.6 Coordinates and who posted the listing (data version 2)
The Nhà Tốt API returns the **property's** coordinates (`latitude`, `longitude`, `location`, `location_id`); the first crawl did not store them (decision D01), so Nhà Tốt was crawled again with the coordinates (D86, D87) and sliced by district (D88). Alonhadat has only a text address, so its coordinates are approximated by geocoding the street + district with OpenStreetMap and are kept only when they agree with Nhà Tốt coordinates (D90). Same columns for both sources, blank where unknown:

| Column | Meaning |
|---|---|
| `latitude`, `longitude` | WGS84 coordinates |
| `geo_source`, `geo_quality` | `api` (Nhà Tốt), `street_verified` (Alonhadat geocode within 2 km of the Nhà Tốt median on the same street + district), `district_plausible` (within 10 km of the district median), blank = none |
| `osm_id` | OpenStreetMap object id given by Nhà Tốt (about 50% of listings) |
| `is_company_ad`, `is_owner_listing`, `poster_is_business` | who posted the listing, see D91 |

Coverage: Nhà Tốt 24237 of 24241 listings (99.98%); Alonhadat 1376 of 2041 (67.4%: 667 `street_verified`, 709 `district_plausible`, 665 blank). For the 972 Alonhadat listings that can be compared with a Nhà Tốt street, the geocoded point is 0.78 km from the Nhà Tốt median (median), 4.7 km at the 90th percentile, and 74.6% are within 2 km; the others were rejected.

EDA of the new fields (24240 Nhà Tốt listings, ward fixed effects, controls: log area, floors, house type; `qc/extra_fields_*.csv`):

| Field | Coverage | Finding |
|---|---|---|
| `is_company_ad` (listing of a business account) | 82% flagged | **−6.0%** price/m² within the same ward (95% CI −7.5% to −4.5%); without fixing the ward the sign is **+20%** because business listings sit in expensive wards |
| Project name (`pty_project_name`) | 2.6% | **+14.7%** (CI +10.1% to +19.4%) |
| `contain_videos` (code 1 or 2, meaning not documented by the site) | 100% | +0.4% (CI −1.0% to +1.9%): no effect |
| `chinh_chu` of Alonhadat (`is_owner_listing`) | 11 of 2041 listings | +45% but CI −18% to +156%: no conclusion (too few ticks) |
| Coordinates as a smooth function | 99.98% (Nhà Tốt) | Out-of-sample R² of log(price/m²): province 0.389 → + old district 0.680 → + ward 0.705; province + cubic polynomial of (lat, lon) 0.433; old district + polynomial 0.681. **Raw coordinates add nothing to the old district**; they would need another use (prices of neighbouring listings, distances) |

Caveats: `is_company_ad` = 0 means the API does not flag the listing (in a sample of 100 listings: 78 flagged, 22 without the key, never `false`), which we read as "not flagged"; it was not verified on a larger scale. The modelling stage tests the coordinates as a candidate (section 3.3: the coordinates built from the address are kept) and does not use the poster type (D101).

---

## 3. Method

### 3.1 Quality checks and data exploration
After merging, we checked missingness by source, "unticked" fields against the description, price/m² between the two sources, distribution tails and duplicates (notebook 04). Notebook 05 answers 9 questions: price distribution, price vs area, location, house attributes, flags from the description, correlations, missing values, time, and choice of model family.

### 3.2 Exploratory model and evaluation protocol
This part checks whether the data is good enough to model; it is **not the official modelling stage**.
- **Target:** `log(price)`.
- **Location:** smoothed target encoding ward → old district → province, computed **inside each fold** (with out-of-fold residuals inside the training set); no one-hot, no street-level encoding (overfits).
- **Models:** baseline "median price/m² by old district × area", Ridge, and gradient boosting (`HistGradientBoostingRegressor`) with missing values left as is.
- **Evaluation:** `GroupKFold(5)` by `house_group_id`, repeated with 3 seeds; all preprocessing parameters are learned on the training set only.
- **Columns banned from the features:** `price_per_m2_vnd`, `price_raw`, `outlier_price_per_m2`, raw `title`/`description`, identifiers.

### 3.3 Modelling (round 3, data version 2)
Code: `src/model/`; decisions D95-D108 in the decision log; every table: [`docs/model_results.md`](docs/model_results.md); walkthrough: notebooks 06 (dev set) and 07 (test set). The steps, in the order they were done:

1. **Model comparison** (`run_compare.py`): 11 predictors on the same features (baseline district median price/m² × area; OLS, Ridge, LASSO; decision tree; random forest; HistGradientBoosting, LightGBM, XGBoost, CatBoost with native categoricals, CatBoost + target encoding), nested random search (12 configurations, 3 inner folds inside each outer fold). Boosting wins by 3.5-4.5 points over the linear models; CatBoost + TE is the model tuned from here on.
2. **Post-processing** (`run_post.py`): sample weights on the price tails (worse), quantile models q10/q90 with conformal calibration (CQR) for the 80% interval, price segments from the predicted price, a Hồ Chí Minh City-only model (no gain), permutation importance by feature group.
3. **Baseline** (`run_improve.py`): street and street-within-district target encoding (+0.20 point), TF-IDF 1-2-grams of title + description with every money expression masked, a Ridge predicting the location residual out-of-fold and 20 SVD components (+0.68). Baseline = these features with CatBoost + TE, **14.97%** on dev.
4. **Weak points of the baseline:** higher error outside Hồ Chí Minh City (14.5% there, 19.8% in Hà Nội, 22.9% in the small provinces); location only through administrative units; the median street has one dev listing. Two kinds of information were added, each as one feature group with the same model and parameters (`run_round2.py`):
   - **Coordinates.** The source's own coordinates (data version 2) were audited: many Nhà Tốt points are area centroids shared by several streets. The comparison (on top of the external prices): no coordinates 14.10%, the source's coordinates 14.00% (p = 0.06), **coordinates built from the address** (street centroids from Nominatim and the OpenStreetMap Vietnam extract, ward centroid as fallback; built in round 2) **13.89%** (p = 0.002). The built coordinates are kept (simplest within 0.1 point of the best; both sets together 13.84%). Features: latitude, longitude, two 45° rotations, distance to the city centre, confidence level, median log(price/m²) and mean distance of the 10 and 30 nearest training listings (out-of-fold) and of 12.7 k external Hồ Chí Minh City listings with coordinates.
   - **External market prices.** 1.22 million house listings of `tinixai/vietnam-real-estates` (06/2025-03/2026), cleaned with our thresholds, keyed by new province | old district | normalised street, shifted to 03/2026 with the city slopes of a hedonic monthly index; per street and district: median, quartiles and count of log(price/m²), by street-front / alley, the street's premium, typical area / floors / frontage / road width; plus a LightGBM **transfer model** trained on the external listings alone (`ext_model_z` = predicted log price/m², `ext_model_price_log` = plus log area). +0.87 point on the baseline. Not pooled as training rows (8-17 months older, no descriptions, old wards, 53 times our size).
5. **Combination, tuning, final model:** both groups 13.88% (without the external prices 14.43%, without the coordinates 14.10%); random search for CatBoost + TE (depth 10, learning rate 0.03, 3000 iterations) → **13.63%** per seed. Ensembles across libraries are at most 0.08 point better (below the threshold), so the final model is **CatBoost + TE × 5 seeds**. Re-checks on the final features: tail weights and a Hồ Chí Minh City-only model still do not help.
6. **Diagnostics** (`run_diagnostics.py`, XGBoost on the final features): training 3.4% vs validation 14.1%; the learning curve still falls (16.3% → 14.1% from 10% to 100% of the training houses); paired tests over the 15 folds.
7. **Test set** (`run_holdout.py`), **checks of the split** (`src/model_check/leak_twins.py`, `ext_overlap.py`), **reference spread of asking prices** (`noise_floor.py`), **demo conditions** (`predictor.py --demo-eval`).

Tried and not used (kept in the code and in the decision log): price-per-m² target (+0.02), poster type (column means different things in the two sources and is not available to a user; +0.05), PhoBERT / multilingual-e5 embeddings (−0.06 to +0.01), the variants of the source's coordinates, tail weights, a Hồ Chí Minh City-only model, ensembles across libraries.

### 3.4 Time analysis
- **Monthly hedonic price index:** regress `log(price/m²)` on district effects, log area, street position, house type and month dummies; holding the listing mix fixed separates the price trend from changes in the type of listings.
- **Forward-in-time test** (train 06-12/2025, test 01-03/2026): compare a model without time (S0), a model with the trend fitted on the past subtracted (S1), and a model using the true index (S2, upper bound).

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
| Gap between the two sources | Alonhadat price/m² is 1.36 times that of Nhà Tốt (pooled), 1.14 times when compared within the same ward × house type |

### 4.2 Data readiness check with the exploratory model
Exploration stage, data version 2, before the modelling: `GroupKFold(5)` by `house_group_id`, 3 seeds, **no hyperparameter tuning**. The numbers show that the data carries a real signal; they are not results of the project's model (section 4.3). The result file of this run was not saved in this branch (`qc/v1/model_check_results.csv` holds the version-1 run).

| Model | median APE | Within ±20% | R² (log) |
|---|---:|---:|---:|
| Baseline: median price/m² by old district × area | 26.3% | 39.1% | 0.665 |
| Ridge + location encoding | 19.1% | 51.8% | 0.810 |
| GBM without location encoding (province only) | 21.1% | 47.9% | 0.774 |
| **GBM + location encoding** | **15.96%** | **59.4%** | **0.855** |
| GBM + location, without flags extracted from the description | 16.4% | 58.2% | 0.847 |

Sanity checks: label shuffling gives R² = −0.002; a random per-listing split gives almost the same result as the group split (15.78% vs 15.96%); this gap alone does not show that re-posts cannot leak, so the modelling stage groups re-posts further (`split_group`) and checks the split directly (section 4.3). Using 25% of the data gives an error of 17.3%, 100% gives 16.1%: adding more listings of the same kind helps less and less. Source code: [`src/model_check/readiness_check.py`](src/model_check/readiness_check.py).

**Error analysis of the exploratory model.**
- Houses under 2 billion: error 23.6% and over-predicted; houses over 20 billion: error 25.2% and under-predicted (shrinkage towards the mean).
- Hồ Chí Minh City error 14.7%, Hà Nội 20.0%, other provinces 20.7% (less data).
- The 80% prediction interval (10th-90th percentile) covers only 72.9%, so it needs calibration before use.
- The same house posted several times differs by a median of ≈ 8.8%, between the two sources ≈ 17.9%; this is the inherent noise of asking prices.

### 4.3 Modelling results (data version 2)

**Model comparison on dev** (`GroupKFold(5)` by `split_group`, 3 seeds, best configuration of the nested random search; figure `docs/figures/model_compare.png`):

| Model | median APE | Within ±20% | R² (log) |
|---|---:|---:|---:|
| Baseline: median price/m² by old district × area | 26.4% | 39.1% | 0.663 |
| OLS / Ridge / LASSO | 19.3% / 19.3% / 19.2% | 51.4% / 51.5% / 51.7% | - / 0.808 / 0.804 |
| Decision tree (pruned) | 20.2% | 49.6% | 0.767 |
| Random forest | 16.2% | 58.3% | 0.837 |
| LightGBM / HistGradientBoosting | 15.9% / 15.9% | 59.6% / 59.7% | 0.854 / 0.854 |
| XGBoost / CatBoost (native categoricals) | 15.8% / 15.8% | 59.8% / 60.1% | 0.853 / 0.860 |
| **CatBoost + target encoding** | **15.75%** | 60.0% | 0.859 |

Shuffled labels: 45.8%. OLS's R² is meaningless because a few rows get absurd predictions from rare one-hot columns.

**From the baseline to the final model on dev** (CatBoost + TE, 3 seeds; figure `docs/figures/model_round2.png`):

| Step | median APE | Change |
|---|---:|---:|
| Comparison features (location encodings province → old district → ward, flags) | 15.75% | |
| + street encodings (+0.20) and TF-IDF text features (+0.68) = **baseline** | 14.97% | −0.78 |
| Baseline + external prices with the transfer model | 14.10% | −0.87 |
| Baseline + external prices + source's coordinates | 14.00% | −0.09 more (p = 0.06) |
| **Baseline + external prices + built coordinates** | **13.88%** | −0.21 more (p = 0.002) |
| Same, without the external prices (ablation) | 14.43% | |
| + tuned CatBoost + TE (depth 10, learning rate 0.03, 3000 trees) | **13.63%** | |
| Ensemble of the best 4 libraries (not used: 0.08 point, below the threshold) | 13.55% | |
| Final model with 3 seeds averaged | 13.30% | |

**Held-out test set** (3955 listings, models fitted on the whole dev set, 5 seeds, **scored once**; D105):

| | Final model |
|---|---:|
| median APE | **12.69%** |
| Within ±20% / ±10% | **68.8%** / 40.1% |
| R² (log price) | **0.898** |
| MAPE | 19.4% |
| MAE / median absolute error | 1974 / 694 million VND |
| Median bias | −0.7% |
| median APE Hồ Chí Minh City / Đà Nẵng / Hà Nội / other provinces | 12.1 / 12.5 / 14.0 / 16.1% |
| median APE alley house / street-front house / villa, townhouse | 12.0 / 13.7 / 14.1% |
| Bias D1 (cheapest tenth) / D10 (most expensive tenth) | **+15% / −11%** |
| Segments at 3 / 10 billion: accuracy, macro-F1 | 88.3%, 0.865 (no low ↔ high confusion) |
| 80% prediction interval: raw → after CQR; median width | 58.5% → **83.9%**; 91% of the predicted price |
| Coverage at D1 / D10 after CQR | 66% / 70% |

**Checks of the split and subgroups** (`qc/model_holdout_subgroups_r3.csv`, `qc/leak_twins.csv`, `qc/ext_overlap_summary.csv`):

| Test subgroup | n | median APE |
|---|---:|---:|
| All test listings | 3955 | 12.69% |
| Not matched with an external listing (same street, same price, area within 2%) | 3486 | 12.97% |
| No near-copy in dev (same street, floors, bedrooms, area within 5%; price not used) | 3535 | 13.09% |
| Neither | 3161 | 13.30% |

11.4% of all our listings match an external listing against 7.3-7.6% for placebo copies with the area moved by ±10%, so roughly 4% are likely the same house listed months earlier on the external site; a matched listing is not proven to be the same house, and the better error on matched listings is not attributed to re-listing. Listings with a near-copy in dev are predicted better in the test set (9.7%) and equally in the dev folds (10.8% vs 14.0%), so they do not distort the dev-to-test comparison; we do not claim that leakage is fully excluded.

**Demo conditions** (`qc/model_demo_eval.csv`): with only the form's fields (no usable area, depth, direction, furnishing, tick-boxes; `source` set to Nhà Tốt) the test error is **13.03%** (within ±20% 68.1%, interval coverage 84.8%). The predictor reproduces the test predictions exactly when all fields are given (D107).

**Importance by feature group** (final features, permutation, `qc/model_recheck_importance.csv`): external price priors 0.50 (RMSE increase on the log scale), description text 0.09, area 0.03, legal status 0.02, nearest-neighbour prices 0.02, coordinates 0.015. The transfer prediction `ext_model_price_log` already carries location and area, so those groups look small once it is present.

**Reference spread of asking prices** (`qc/noise_floor.csv`): predicting each listing of a house group with ≥ 2 listings by the median price of its other listings gives 10.8% when identical prices are left out (66% within ±20%). This is a reference for how far the asking prices of one house differ, not a lower bound of the error.

**Test vs dev.** The test (12.69%) is better than the dev mean per seed (13.63%) and the 3-seed average (13.30%); the final fit uses all dev rows (a dev fold trains on 80%) and 5 seeds, and the rest is the variation between splits.

### 4.4 Time factor (exploratory survey)
The price index comes from the external data; the forward-in-time test uses a simple, untuned tree model on the `tinixai` source.


| | Hà Nội | Hồ Chí Minh City |
|---|---|---|
| Controlled price index, `tinixai` 06/2025 → 03/2026 | **+14.1%** (≈ +1.5%/month) | **+4.9%** (≈ +0.5%/month) |
| Raw median price/m² (uncontrolled) | +15.5% | −0.8% |
| Model without time: bias on the test months | −7.1% | −4.5% |
| After trend adjustment | +0.7% | −2.5% |
| median APE: without time → adjusted | 18.45% → 18.30% | 17.24% → 17.08% |

Remarks: the raw median for Hồ Chí Minh City hides the real increase because the listing mix changed, so a controlled index is needed. Time adjustment fixes the systematic bias but does not improve per-house accuracy noticeably, because the noise between houses is much larger than the price drift of 1-2%/month. Time should therefore be used as a **drift adjustment**, not as a raw feature.

---

## 5. Discussion and limitations

- **Asking prices, not transaction prices** (listed high, negotiated down); the model learns what sellers ask in 10-12/2026.
- **Price extremes:** the cheapest tenth of the test listings is over-predicted by about 15% and the most expensive tenth under-predicted by about 11%; tail weights and the new information sources did not change this in any round.
- **Prediction interval:** after conformal calibration the 80% interval covers 83.9% overall but is wide (median width 91% of the predicted price) and covers only 66% / 70% in the cheapest / most expensive tenth.
- **Re-posts and overlaps:** `split_group` joins the re-posts we can recognise, but 10.6% of the test listings still have a similar listing in dev and about 4% of our listings may also be in the external data; results without both groups are reported (13.30%), and leakage is not claimed to be fully excluded.
- **Short and skewed data:** about 8 weeks, 74% Hồ Chí Minh City; Hà Nội (14.0% on test) and the small provinces (16.1%) are less reliable.
- **External data:** 8-17 months older than ours, shifted only with a city-level trend to 03/2026; a street whose price moved differently from its city keeps an outdated level.
- **The two sources do not share the same price level**; the number of floors matches in only 77% of same-house pairs. The model keeps the `source` column (the demo sets it to Nhà Tốt).
- **Price levels cannot be compared across time windows from different sources**, and the two gaps 05/2024-05/2025 and 04-10/2026 have no data; the demo does not extrapolate the price to other months.
- **Nhà Tốt's `posted_date` is the latest refresh**, not the first posting date; listing age and the "price reduced" flag are not used because they are post-posting information.
- **Small remaining data-stage leakage:** the selection of the 23 description flags and the outlier thresholds used the whole data set.
- Rule-based extraction from the description has errors; the built coordinates are street centroids (no house numbers), so many listings share a point.

---

## 6. Future work

1. **The two price tails:** more data on very cheap / very expensive houses, or separate models by area range × house type (observable at prediction time, unlike price).
2. **Hà Nội and the small provinces:** more crawling there; the external prices help, but our own data is thin.
3. **Better coordinates:** house-level positions are not available (no house numbers, privacy); the source's own coordinates could be cleaned point by point (many are area centroids) before they are compared again.
4. **External overlap:** remove the external listings that match our listings from the external tables, decided on dev, and re-measure.
5. **Per-prediction explanations** (SHAP) in the demo; currently it returns the price, interval, segment and similar listings.
6. **Demo accepting entirely new addresses:** the form requires the old district; it could be inferred from the new ward (93.5% of the 645 wards map to one old district).
7. **Extension over time:** collect periodically, add the first posting date from `orig_list_time`, and only then model time (the drift function `src/model/drift.py` is kept but not used by the demo).

---

## 7. Project structure and how to reproduce

```
.
├── data/
│   ├── raw/                  original crawled data (not on Git: contains phone numbers)
│   ├── processed/            cleaned data, merged table, data dictionary, external look-up tables,
│   │   └── qc/               evidence and result tables (qc/v1/: results on data version 1)
│   └── external/             external data (hf/ not on Git, downloaded with download_hf.py), geocode caches
├── app.py                    Streamlit demo (listing form → price, 80% interval, segment, similar listings)
├── README.txt                short installation and run instructions (course requirement)
├── notebooks/                01 clean Alonhadat · 02 clean Nhà Tốt · 03 merge · 04 quality checks ·
│                             05 EDA and exploratory model · 06 modelling · 07 evaluation (read finished results, outputs included)
├── src/
│   ├── collect/              crawlers (Nhà Tốt API, Alonhadat Selenium and requests) and append_new_nhatot.py
│   ├── clean/                parsing / normalisation / extraction; add_extra_fields.py (coordinates, poster type);
│   │                         house_groups.py (split_group, the last cleaning step)
│   ├── external/             old/new addresses, external data tables, hedonic price index, forward-in-time test
│   ├── model_check/          readiness check, EDA of the new fields, coordinate audit and signal, near-copies (leak_twins),
│   │                         external overlap (ext_overlap), reference spread of asking prices (noise_floor)
│   └── model/                data · features · text_model · models (dispatcher) · models_linear_tree · models_boosting ·
│       │                     evaluate · extra (external prices, coordinates, k-NN) · drift (not used by the demo)
│       ├── run_compare (comparison, nested tuning) · run_post (weights, intervals, segments, regions, importance) ·
│       │   run_improve (street encodings, text, ensemble, re-tuning) · run_round2 (new information sources, combination,
│       │   tuning, final models) · run_diagnostics (train/validation, learning curves, hyper-parameters, paired tests) ·
│       │   run_recheck (re-checks on the final features) · run_holdout (test) · report (docs/model_results.md)
│       ├── predictor.py      prediction for new listings (used by app.py)
│       └── tables/           one-off look-up tables: external_prices · external_model · geocode · osm_streets ·
│                             external_coords · embed_text (embedding experiment, not used)
└── docs/                     final report, data-stage report, decision log, external data note, model plan and results, figures
```

**Installation** (Python 3.10):
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Reproduction** (run from the project root):

| Step | Command / file | Notes |
|---|---|---|
| Cleaning | `notebooks/01`, `02` | needs raw data (not on Git) |
| Merge, checks, EDA | `notebooks/03` → `python src/clean/add_extra_fields.py` → `python src/clean/house_groups.py` → notebooks `04`, `05` | `house_groups.py` writes `split_group` into `housing_merged.csv` (idempotent) |
| Download external data | `python src/external/download_hf.py` | about 2 GB; skip if using the provided `external_listings.parquet` and look-up tables |
| External data and time | `python src/external/build_external.py` → `time_index.py` → `time_forward_test.py` → `plot_time.py` | |
| Look-up tables | `python src/model/tables/external_prices.py` → `tables/external_model.py` → `tables/geocode.py` (Nominatim, 1 request/second) → Geofabrik `vietnam-latest.osm.pbf` into `data/external/osm/` → `tables/osm_streets.py` → `tables/external_coords.py` | the built tables (`ext_prior*.csv`, `ext_model*.csv`, `geocode_*.csv`, `osm_streets.csv`) are on Git |
| Model, stages 1-4 | `python src/model/run_compare.py` → `run_post.py` → `run_improve.py` | about 2 hours on a 40-core machine with `--n-jobs 8 --threads-per-fit 5` |
| Model, new sources and final | `python src/model/run_round2.py --steps ref,ext,extm,geo,poster,emb,combo,tune,final --space cat_te_wide --tune-iter 12 --n-jobs 8 --threads-per-fit 5 --geo-sources old new new_strict new_fb both` (the final configuration was re-run with `--steps combo,final --geo-sources old both --params-json data/processed/qc/model_round2_final_both_ens3.json`) → `run_diagnostics.py` → `run_recheck.py` | about 6 hours on a shared 40-core machine |
| Test set (once) | `python src/model/run_holdout.py --final data/processed/qc/model_round2_final.json --tag _r3 --seeds 0 1 2 3 4` | writes `model_final_r3.joblib` (230 MB, not on Git) |
| Checks | `python src/model_check/leak_twins.py` → `ext_overlap.py` → `noise_floor.py` → `python src/model/report.py` | |
| Demo | `python src/model/predictor.py --build` → `--check 3955` (must report 0 difference) → `--demo-eval` → `streamlit run app.py` | runs on a laptop, no GPU or network needed |
| Re-crawl | `python src/collect/crawl_nhatot.py --out data/raw/nhatot_areas_raw.csv --area-v2 13108 …` then `append_new_nhatot.py`; `python src/collect/crawl_alonhadat.py --resume --max-items N` | Alonhadat rate-limits; the crawler waits for a person and never bypasses a limit |

If you see English values or numbers with `.0` when re-running a notebook, restart the kernel and run from the top.

---

## 8. Documents, data sources and licences

**Project documents**
- [`docs/HousePricePrediction_Group3.docx`](docs/HousePricePrediction_Group3.docx): **final report** (English).
- [`docs/decision_log.md`](docs/decision_log.md): decision log, 108 decisions (chose A, not B, and why), anti-leakage rules, defence questions.
- [`docs/model_results.md`](docs/model_results.md): every modelling table and figure (generated by `src/model/report.py`).
- [`docs/cleaning_integration_report.md`](docs/cleaning_integration_report.md): cleaning and integration report.
- [`docs/external_data_and_time.md`](docs/external_data_and_time.md): external data, old/new addresses, time analysis.
- [`docs/experiment_plan.md`](docs/experiment_plan.md): experiment plan of rounds 1-2 and deviations.

**Data sources and licences** (checked on 08/12/2026 from the Hugging Face metadata; Kaggle pages could not be checked automatically):

| Source | Used for | Licence |
|---|---|---|
| Alonhadat, Nhà Tốt / Chợ Tốt (public API) | our own listings | terms of use not checked (`robots.txt` of Alonhadat not checked, D89); no seller data kept; raw data not published |
| `tinixai/vietnam-real-estates` (Hugging Face) | external price tables and transfer model (final model), time analysis | **CC BY-NC 4.0**: non-commercial use with attribution (this README and the report give it) |
| `QuangHoDev/removed_outliers_data`, `QuangHoDev/go-vap-data` (Hugging Face) | coordinates of 12.7 k external Hồ Chí Minh City listings for the external nearest-neighbour prices (final model) | **no licence declared** |
| `MikeGreen2710/s1` (Hugging Face) | time analysis | **no licence declared** |
| Kaggle *Vietnam Housing Dataset 2024*, *House Pricing Ho Chi Minh City*, `crawl_data.csv` | time analysis | not checked |
| OpenStreetMap (Nominatim, Geofabrik extract) | built coordinates | © OpenStreetMap contributors, **ODbL** (the geocode tables in `data/external/` are derived databases under ODbL) |

The data without a declared licence is used for study only and should not be redistributed outside the course; the repository should stay private.

**Libraries.** pandas, numpy, scipy, scikit-learn, xgboost, lightgbm, catboost, pyarrow, matplotlib, requests, BeautifulSoup4, Selenium, streamlit, nbclient / nbformat / ipykernel (see `requirements.txt`). The cleaning, merging, analysis and modelling code was written by the team.
