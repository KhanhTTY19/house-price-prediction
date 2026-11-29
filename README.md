# Predicting asking prices of houses for sale in Vietnam

**Course:** Introduction to Data Science (IT4142E), Hanoi University of Science and Technology

---

## Summary

This project builds a data-science pipeline to **predict the asking price of residential houses in Vietnam** from the information in a listing. We collected data from two real-estate classified sites (Alonhadat, Nhà Tốt), cleaned and merged it into a table of **23 139 listings × 68 columns**, explored it to answer the questions that decide how to model, then built the **official prediction model** (comparison of 5 gradient boosting families and Ridge, nested tuning inside GroupKFold, text features from the description, ensemble) and evaluated it **once on a held-out test set**. Main results:

1. **Location is the dominant price factor:** it explains about 70 % of the out-of-sample variance of log(price/m²); next come the size of the building (number of floors, area) and the legal status.
2. **Official model** on the **held-out test set** (3 466 listings, 15 % of house groups, never used during model selection). Round 1 (average of 4 gradient boosting models × 5 seeds, location encoding province → old district → ward, text features from the description): **median percentage error 14.1 %**, 65 % of listings within ±20 %, R² = 0.90 on log price; compared with 26.9 % for the "median price/m² by district" baseline and 16.25 % for the exploratory model. Round 2 adds two sources of information the model had not seen: **street-level price levels learned from 1.2 million external listings** (lookup table + transfer model, no row mixing) and **street-centre coordinates** (OpenStreetMap) with the prices of the nearest listings. This brings the test error down to **12.5 %**, 68 % within ±20 %, R² = 0.91 (second test scoring, configuration fixed on dev; D85). The low / medium / high segment (below 3 billion, 3–10 billion, above 10 billion VND) derived from the predicted price is correct 88.7 % of the time. The 80 % prediction interval after conformal calibration covers 82.3 %. The noise floor of asking prices (the same house posted several times at different prices) is measured at 6–11 %, so 12.5 % is already close to the limit of this kind of data. Label shuffling and random split versus group split show no leakage.
3. **Time factor** (exploratory survey on about 1.6 million additional listings from 2023–2026): the area-controlled price rose clearly in Hà Nội (+14.1 % in 9 months), less in Hồ Chí Minh City (+4.9 %). Adding time only **removes the systematic bias** in the forward-in-time test; it does not make per-house predictions more accurate.

Full report: [`docs/HousePricePrediction_Group3.docx`](docs/HousePricePrediction_Group3.docx). Log of 85 technical decisions with reasons: [`docs/decision_log.md`](docs/decision_log.md) (decision log).

---

## 1. Problem statement

**Statement.** Given a listing of a residential house for sale with its attributes (province, ward, street, house type, land area, dimensions, number of floors, number of rooms, road width, legal status, description…), predict the **asking price (VND)**.

| Aspect | Content |
|---|---|
| Problem type | Supervised learning, **regression**; the target is used as `log(price)` |
| Unit of analysis | **One listing** (not a transaction, not a house); one house may have several listings |
| Scope | Detached residential houses (alley houses, street-front houses, villas/townhouses); apartments, land plots and offices are excluded |
| Metrics | Median absolute percentage error (median APE), share within ±20 %, R² on log price |

House prices range from under 1 billion to hundreds of billions of VND, so percentage error reflects quality better than absolute error.

**Research questions and hypotheses.**

| Question | Hypothesis | Result |
|---|---|---|
| RQ1. How much of the price is decided by location? | H1. Location explains most (> 50 %) of the out-of-sample variance of log(price/m²) | ≈ 70 %: supported |
| RQ2. How do size and legal status affect price once location is fixed? | H2. Price rises with area but less than proportionally. H3. More floors, wider roads and clear legal status raise the price. H4. House orientation is negligible | Elasticity ≈ 0.52; floors 1 → 6+: −32 % → +70 %; orientation ≈ 0: all three supported |
| RQ3. Which model predicts well? | H5. Gradient boosting + target encoding reaches median APE < 20 % | 14.1 % on the held-out test set (ensemble of 4 GBMs + text): supported; the four GBM libraries differ by < 0.6 points |
| RQ4. Does time affect price? | H6. Within the 7 weeks of our own crawl, price does not change with posting date. H7. In a longer source there is a clear trend. H8. Time adjustment makes per-house predictions more accurate | H6, H7 supported (H7 clear in Hà Nội, weak in Hồ Chí Minh City). H8 **not supported** for accuracy, it only removes bias |

The checks use the same data as the exploration, so this is exploratory evidence, not an independent test.

---

## 2. Data

### 2.1 Sources and collection
- **Alonhadat** (alonhadat.com.vn): collected from HTML (Selenium and requests).
- **Nhà Tốt / Chợ Tốt** (nhatot.com): public endpoint `gateway.chotot.com/v1/public/ad-listing`, pause ≥ 3 seconds between requests, no seller identifiers collected.

We collected 2 149 Alonhadat listings and 21 673 Nhà Tốt listings (raw). Listings are concentrated in October–November 2026 (99 % of Nhà Tốt listings fall within 29/09–20/11/2026).

### 2.2 Cleaning and integration
After cleaning, 2 046 and 21 194 listings remain; after merging and removing 101 duplicates across the two sources, there are **23 139 listings × 68 columns** (Nhà Tốt 21 194, Alonhadat 1 945), covering 27 provinces/cities and 655 wards/communes, with **72 % in Hồ Chí Minh City**. Main principles:

- **English column names with units** (`price_vnd`, `land_area_m2`…); **categorical values kept in Vietnamese** as on the source sites.
- Prices converted to numeric VND (tỷ, triệu, triệu/m², the typo "tỷ/m²"); price/m² added with the same formula for both sources.
- Addresses split into province, old district, ward, street; Unicode and tone marks normalised.
- **Empty is not zero:** an unticked "check" field is missing, not 0; unknown legal status is left empty.
- Apartments, land, offices and rental/transfer listings removed; hard thresholds (price ≥ 100 million, area 10–5000 m², price/m² 1 million – 2 billion). Outliers are **flagged, not deleted**.
- Rule-based extraction from the description: 23 `txt_*` flags (near a market, car access, corner house…), rental income, filling missing values from text. Only flags with a real signal are kept (checked with residual analysis).
- Listings of the same house get a `house_group_id` (19 016 groups) so that data splits do not leak.

Data dictionary: [`data/processed/data_dictionary.csv`](data/processed/data_dictionary.csv).

### 2.3 Privacy
The original descriptions contain seller phone numbers, so **raw data is not pushed to Git**; the cleaned data has phone numbers masked, but the descriptions are still text written by the posters, so the repository should stay private.

### 2.4 External data for the time analysis
Our own crawl spans only about 7 weeks, so to study the time factor we added existing sources (the lecturer allowed using additional existing data as support):

| Source | Period | Size after cleaning |
|---|---|---:|
| `tinixai/vietnam-real-estates` (Hugging Face) | 06/2025 – 03/2026, continuous | 1 330 800 |
| `MikeGreen2710/s1` (Hugging Face) | 02/2023 – 04/2024 | 226 309 |
| Kaggle *Vietnam Housing Dataset 2024* | 2024, month unknown | 30 223 |
| `crawl_data.csv` (Hồ Chí Minh City) | 09/2022 – 12/2023 | 5 850 |
| `HousePricingHCM.csv` | daily series 2017 – 06/2022, Districts 1–9 | used only as a reference index |

External data is **not mixed in as training rows** of the main model because it comes from different sources, is shifted in time, lacks half of the columns and is 53 times larger (year would be confounded with source and area; decision trees do not extrapolate in time). In round 2 of the modelling, the `tinixai` set is used differently: as a **lookup table of price levels per street** and as an auxiliary model trained separately on the external data, both serving as input features for our listings (section 3.3, D79). Two periods, **05/2024–05/2025** and **04–10/2026**, have no per-listing data in the public sources we found.

### 2.5 Old and new addresses
From 07/2025 Vietnam merged 63 provinces into 34 and abolished the district level (Resolution 202/2025/QH15). Our crawled data has the **new province and ward** but still keeps the **old district**; the external sources (including listings after 07/2025) all use **old** addresses. The common spatial key is **new province | normalised old district**, with a 63→34 mapping table and the merge of Quận 2, Quận 9 and Thủ Đức into "Thủ Đức" (merged since 2021). The key matches 98.7–100 % across sources. **Wards are not used across periods** because the old → new ward mapping is many-to-many. Details: [`docs/external_data_and_time.md`](docs/external_data_and_time.md) (external data and time analysis note).

---

## 3. Method

### 3.1 Quality checks and data exploration
After merging, we checked missingness by source, "unticked" fields against the description, price/m² between the two sources, distribution tails and duplicates (notebook 04). Notebook 05 answers 9 questions: price distribution, price vs area, location, house attributes, flags from the description, correlations, missing values, time, and choice of model family.

### 3.2 Exploratory model and evaluation protocol
This part checks whether the data is good enough to model; it is **not the official modelling stage**.
- **Target:** `log(price)`.
- **Location:** smoothed target encoding ward → old district → province, computed **inside each fold** (with out-of-fold residuals inside the training set); no one-hot, no street-level encoding (overfits).
- **Models:** baseline "median price/m² by old district × area", Ridge, and gradient boosting (`HistGradientBoostingRegressor`) with missing values left as is.
- **Evaluation:** `GroupKFold(5)` by `house_group_id` (the same house never appears in both train and test), repeated with 3 seeds; all preprocessing parameters are learned on the training set only.
- **Columns banned from the features:** `price_per_m2_vnd`, `price_raw`, `outlier_price_per_m2`, raw `title`/`description`, identifiers.

### 3.3 Official model
Code: `src/model/` (plan and deviations from the plan: [`docs/experiment_plan.md`](docs/experiment_plan.md) (experiment plan); decisions D64–D77 (round 1) and D78–D85 (round 2) in the decision log; full results: [`docs/model_results.md`](docs/model_results.md)).
- **Held-out test set:** 15 % of house groups (`GroupShuffleSplit`, seed 2025) split off before any choice; every comparison, tuning step, feature selection, segment threshold and interval calibration uses only the remaining 85 % (dev) with `GroupKFold(5)` by `house_group_id`, 3 seeds.
- **Nested tuning:** random search (12 configurations, 3 inner folds) inside each outer fold; "nested" and "global best" results are reported side by side to show that parameter selection does not inflate the numbers.
- **Models compared (11):** baseline median price/m² by old district × area; OLS linear regression, Ridge, LASSO; decision tree; Random Forest; HistGradientBoosting, LightGBM, XGBoost, CatBoost (native categoricals) and CatBoost + target encoding. Diagnostics following the lectures: train vs validation error, learning curves, effect of number of trees and depth, paired tests between the final models (`run_diagnostics.py`, notebook 06).
- **Extra features in the improvement stage:** TF-IDF 1–2-grams on title + description **with every money phrase masked**, Ridge predicting the residual of log(price/m²) after ward encoding, learned out-of-fold inside the training set → one `txt_ridge` feature + 20 SVD components. Tried and dropped: street-level encoding, switching the target to price/m², sample weights on the two price tails, re-selecting the `txt_*` flags inside the fold (see D67–D73).
- **Final model, round 1:** average log price of XGBoost (re-tuned on a wide grid), CatBoost + TE, HistGradientBoosting and CatBoost, each with 5 seeds. **80 % prediction interval** from two quantile models q10/q90, conformal calibration (CQR) on dev. **Segments** low / medium / high with fixed thresholds of 3 and 10 billion VND, derived from the predicted price (reason for the thresholds: D71).
- **Round 2: new sources of information** (D78–D85; code `src/model/tables/{external_prices,external_model,geocode,osm_streets,external_coords}.py`, `extra.py`, `run_round2.py`). The starting point was measuring the **noise floor of asking prices**: for a house posted several times, predicting each listing with the median of the other listings of the same house is still off by 5.9 % (counting same-price copies) to 11.1 % (excluding copies), so the 14.1 % model is already close to the floor and the remaining headroom lies in new information, not in the algorithm. Two sources were added, **on the input side only**, with the test set unchanged: (i) **external price by street**: for each listing, look up in the 1.22 million house listings of `tinixai` (06/2025–03/2026, shifted to the same month with a price drift index) the median, quartiles and count of price/m² on the same street (key new province | old district | normalised street name) and in the same district, plus a LightGBM trained separately on the 1.22 million external listings to predict price/m² from area, floors, rooms, frontage and street; the lookup table and the auxiliary model only read prices of external listings, so there is no leakage; (ii) **street-centre coordinates**: Nominatim for the 655 new wards and the streets with the most listings, street-name matching in an offline OpenStreetMap Vietnam extract (4 km radius around the ward centre) for the rest, ward centre as fallback; from this we derive latitude, longitude, distance to the city centre, the median price/m² of the 10 and 30 nearest training listings (learned out-of-fold) and of the geocoded external listings in Hồ Chí Minh City. Tried and dropped: PhoBERT and multilingual-e5 embeddings of the description (no better than TF-IDF), weights against re-posted listings, NNLS stacking instead of averaging. **Final model, round 2:** average log price of XGBoost (re-tuned), CatBoost + TE and CatBoost, 5 seeds; prediction interval and segments as in round 1.

### 3.4 Time analysis
- **Monthly hedonic price index:** regress `log(price/m²)` on district effects, log area, street position, house type and month dummies; holding the listing mix fixed separates the price trend from changes in the type of listings.
- **Forward-in-time test** (train 06–12/2025, test 01–03/2026): compare a model without time (S0), a model with the trend fitted on the past subtracted (S1), and a model using the true index (S2, upper bound).

---

## 4. Results

### 4.1 Data exploration

| Finding | Figures |
|---|---|
| Price is strongly right-skewed | skewness 15.0 → 0.30 after log; median 5.85 billion VND |
| Location is the number one factor | explains ≈ 70 % of out-of-sample variance of log(price/m²); old district ≈ ward |
| Area | price–area elasticity ≈ 0.52 (0.38 / 0.41 / 0.80 by house type) |
| Number of floors | 1 → 6+ floors: −32 % → +70 % price (province, house type and area fixed) |
| Legal status | "Sổ chung / công chứng vi bằng" is 63 % lower than sổ hồng/đỏ |
| House orientation | effect ≈ 0 |
| Gap between the two sources | Alonhadat price/m² is 1.41 times that of Nhà Tốt (pooled), 1.15 times when compared within the same ward × house type |

### 4.2 Data readiness check with the exploratory model
`GroupKFold(5)` by "same house" group, 3 seeds, **no hyperparameter tuning**. The numbers below show that the data carries a real signal and does not leak; they are not the final results of the project, the official model is done separately (section 6):

| Model | median APE | Within ±20 % | R² (log) |
|---|---:|---:|---:|
| Baseline: median price/m² by old district × area | 26.7 % | 38.9 % | 0.671 |
| Ridge + location encoding | 19.4 % | 51.3 % | 0.812 |
| GBM without location encoding (province only) | 21.0 % | 48.0 % | 0.783 |
| **GBM + location encoding** | **16.25 %** | **58.7 %** | **0.856** |
| GBM + location, without flags extracted from the description | 16.7 % | 57.5 % | 0.847 |

Sanity checks: label shuffling gives R² = −0.003; a random per-listing split gives almost the same result as the group split (16.17 % vs 16.25 %), so there is no sign of leakage. Using 25 % of the data gives an error of 18.0 %, 100 % gives 16.25 %: adding more listings of the same kind helps less and less. Source code: [`src/model_check/readiness_check.py`](src/model_check/readiness_check.py).

**Error analysis.**
- Houses under 2 billion: error 23.6 % and over-predicted; houses over 20 billion: error 25.2 % and under-predicted (shrinkage towards the mean).
- Hồ Chí Minh City error 14.7 %, Hà Nội 20.0 %, other provinces 20.7 % (less data).
- The 80 % prediction interval (10th–90th percentile) covers only 72.9 %, so it needs calibration before use.
- The same house posted several times differs by a median of ≈ 8.8 %, between the two sources ≈ 17.9 %; this is the inherent noise of asking prices.

### 4.3 Official model

**Comparison on dev** (`GroupKFold(5)` by house, 3 seeds, best parameters after nested random search; figure `docs/figures/model_compare.png`):

| Model | median APE | Within ±20 % | R² (log) |
|---|---:|---:|---:|
| Baseline: median price/m² by old district × area | 26.9 % | 38.6 % | 0.667 |
| OLS linear regression / LASSO | 19.5 % / 19.4 % | 51.1 % / 51.3 % | – / 0.805 |
| Ridge + location encoding | 19.5 % | 51.1 % | 0.808 |
| Decision tree (pruned) | 20.7 % | 48.7 % | 0.767 |
| Random Forest | 16.2 % | 58.5 % | 0.838 |
| LightGBM | 16.2 % | 58.8 % | 0.854 |
| HistGradientBoosting | 16.0 % | 59.1 % | 0.855 |
| CatBoost (native categoricals) | 15.9 % | 59.5 % | 0.859 |
| CatBoost + location encoding | 15.7 % | 59.9 % | 0.859 |
| XGBoost | 15.7 % | 59.8 % | 0.854 |
| XGBoost + text features, re-tuned | 14.9 % | 62.3 % | 0.876 |
| **Ensemble of 4 GBMs + text** (per seed / seed average) | **14.7 % / 14.5 %** | 63.0 % / 63.5 % | 0.881 / 0.883 |

Tuning helps by 0.4–0.6 points over hand-set parameters; the four GBM libraries differ by less than 0.6 points; text features are the most effective single step (+0.5 points); the ensemble adds 0.3–0.5 points. Street-level encoding, switching the target to price/m², sample weights on the two price tails and stronger smoothing for sparse areas did not help (D68, D69, D73, D75).

**Round 2 on dev** (same protocol; single tuned XGBoost, reference = final round 1 configuration with TF-IDF; figure `docs/figures/model_round2.png`):

| Added to the 14.87 % reference | median APE | Change |
|---|---:|---:|
| Weights against re-posted listings 1/n, 1/√n | 15.04 % / 14.95 % | worse, dropped |
| PhoBERT / multilingual-e5 embeddings (ridge + PCA) | 14.90 % / 14.90 % | no change, dropped |
| External price by street, 5 columns / all columns | 14.43 % / 14.27 % | −0.43 / −0.59 |
| External price, all columns + transfer model | 14.04 % | −0.83 |
| Coordinates + distance to centre | 14.32 % | −0.55 |
| Coordinates + price of 10/30 nearest listings (+ external Hồ Chí Minh City listings) | 14.27 % / 14.24 % | −0.60 / −0.63 |
| **External price + coordinates combined** (without external price: 14.23 %; without coordinates: 14.03 %) | **13.87 %** | −1.00 |
| Combined + re-tuned (12 configurations, wide grid) | 13.76 % | −1.11 |
| **Ensemble XGBoost + CatBoost + TE + CatBoost** (per seed / seed average) | **13.59 % / 13.28 %** | vs 14.68 % / 14.49 % in round 1 |

Each single model drops by ≈ 1 point when the two new sources are added (XGBoost 13.76 %, CatBoost 13.92 %, CatBoost + TE 14.05 %, HGB 14.25 %, LightGBM 14.29 %); HGB and LightGBM no longer help the ensemble and are dropped; NNLS stacking (13.56 %) is no better than a simple average (D83, D84).

**Held-out test set** (3 466 listings, models fitted on the whole dev set, 5 seeds). Round 1 is the first scoring; round 2 is the **second scoring** on the same test set with a configuration fixed entirely on dev. We report both (D77, D85):

| | Round 1 | **Round 2** |
|---|---:|---:|
| median APE | 14.1 % | **12.5 %** |
| Within ±20 % / ±10 % | 65.1 % / 38.1 % | **68.0 %** / 40.5 % |
| R² (log price) | 0.898 | **0.912** |
| Median bias | +0.4 % | −0.4 % |
| Best single model | 14.0 % | 12.9 % |
| Segments at 3 / 10 billion: accuracy, macro-F1 | 87.9 %, 0.863 | **88.7 %**, 0.873 |
| 80 % prediction interval: raw coverage → after CQR | 70.2 % → 81.7 % | 60.5 % → **82.3 %** |
| median APE Hồ Chí Minh City / Đà Nẵng / Hà Nội / other provinces | ≈ 12 / 14 / 19–24 % | 11.9 / 12.6 / **16.6** / 17.5 % |
| Bias D1 (cheapest) / D10 (most expensive) | +11 % / −11 % | +12 % / −10 % |

In round 1 the ensemble beats the best single model only within noise; in round 2 it is 0.3 points better. The two new sources help **most in Hà Nội and the small provinces**, where our own data is sparse and the external price table fills the gap, which is the expected mechanism.

**Error analysis on test.** The bias by price decile (D1 +12 %, D10 −10 %) **is unchanged between the two rounds**: the new sources do not fix the shrinkage towards the mean, and neither do sample weights (D69). Interval coverage at the two price tails is still short (D1 74 %, D10 73 %) despite calibration. Importance by feature group (round 1, permutation, 5 folds): detailed location > area & dimensions > floors/rooms > house type > flags from the description > legal status (figure `docs/figures/model_group_importance.png`). **Noise floor**: predicting each listing with the median of the other listings of *the same house* is off by 5.9–11.1 %, so the remaining gap between 12.5 % and the floor is mostly asking-price noise (sellers set their own prices, the two sites differ, re-posts change the price), not the model.

### 4.4 Time factor (exploratory survey)
The price index comes from the external data; the forward-in-time test uses a simple, untuned tree model on the `tinixai` source.


| | Hà Nội | Hồ Chí Minh City |
|---|---|---|
| Controlled price index, `tinixai` 06/2025 → 03/2026 | **+14.1 %** (≈ +1.5 %/month) | **+4.9 %** (≈ +0.5 %/month) |
| Raw median price/m² (uncontrolled) | +15.5 % | −0.8 % |
| Model without time: bias on the test months | −7.1 % | −4.5 % |
| After trend adjustment | +0.7 % | −2.5 % |
| median APE: without time → adjusted | 18.45 % → 18.30 % | 17.24 % → 17.08 % |

Remarks: the raw median for Hồ Chí Minh City hides the real increase because the listing mix changed, so a controlled index is needed. Time adjustment fixes the systematic bias but does not improve per-house accuracy noticeably, because the noise between houses is much larger than the price drift of 1–2 %/month. Time should therefore be used as a **drift adjustment**, not as a raw feature.

---

## 5. Discussion and limitations

- **Asking prices, not transaction prices** (listed high, negotiated down).
- **Short and skewed data:** about 7 weeks, 72 % Hồ Chí Minh City; Hà Nội and the small provinces have few listings and are less reliable.
- **The two sources do not share the same price level**; the number of floors matches in only 77 % of same-house pairs. The model keeps the `source` column.
- **Price levels cannot be compared across time windows from different sources:** the source gap of at least about ±10 % (measured with two independent sources in the same month in Hồ Chí Minh City) is confounded with real price movements. The two gaps 05/2024–05/2025 and 04–10/2026 have no data.
- **Macro variables** (interest rates, the pandemic, supply and demand) cannot yet be used as features because there are only a few disjoint windows; they are used only for qualitative explanation.
- **Nhà Tốt's `posted_date` is the latest refresh**, not the first posting date (19.5 % of listings were refreshed more than 7 days after the first posting). Listing age and the "price reduced" flag are not used as features because they are post-posting information.
- **Small remaining leakage:** the selection of the 23 description flags and the outlier thresholds used the whole data set, so the numbers in section 4.2 may be slightly better than reality.
- Rule-based extraction from the description has errors; the external `s1` data keeps only ≈ 40 % of its rows; the licence of each external data set has not been checked; no hyperparameter tuning and no confidence intervals for the price index.

---

## 6. Future work

1. **The two price tails** are still biased by ±10–12 % on test in both rounds and the prediction interval there is under-covering; sample weights, quantile loss and the new sources could not fix it (D69, D70, D85). Remaining options: add data on very cheap / very expensive houses, or separate models by area range × house type (observable at prediction time, unlike price).
2. **Hà Nội and the small provinces** have dropped from 19–24 % to 16.6–17.5 % thanks to the external price table, but are still 5 points above Hồ Chí Minh City: more crawling is needed in these provinces.
3. **Per-prediction explanations** (SHAP) in the demo; currently the demo only returns the price, interval, segment and similar listings.
4. **More precise coordinates:** currently the street centre (84 % of listings) or the ward centre; 1 418 street names are not in OpenStreetMap. House numbers or the coordinates of the listing itself (Nhà Tốt provides them but we deliberately did not collect them, see D01 and D44 in the decision log) would give the true location.
5. **Demo accepting entirely new addresses:** the form currently requires the old district; it could be inferred from the new ward (93 % of the 655 wards map to a single old district).
6. **Model explanation** (SHAP/PDP) and stability checks by source and by region.
7. **Extension over time:** collect periodically to cover many months, add the first posting date from `orig_list_time`, keep the newest copy when removing duplicates.

---

## 7. Project structure and how to reproduce

```
.
├── data/
│   ├── raw/                  original crawled data (not on Git: contains phone numbers)
│   ├── processed/            cleaned data, merged table, data dictionary, evidence tables (qc/)
│   └── external/             external data (hf/ not on Git, downloaded with download_hf.py)
├── app.py                    Streamlit demo (listing form → price, 80 % interval, segment, similar listings)
├── README.txt                short installation and run instructions (course requirement)
├── notebooks/                01 clean Alonhadat · 02 clean Nhà Tốt · 03 merge ·
│                             04 quality checks · 05 EDA and exploratory model ·
│                             06 modelling · 07 evaluation (reads finished results, outputs included)
├── src/
│   ├── collect/              crawlers
│   ├── clean/                shared parsing/normalisation/extraction functions
│   ├── external/             old/new addresses, external data tables, price index, forward-in-time test
│   ├── model_check/          data readiness check (exploratory stage)
│   └── model/                official model: data · features · text_model · models (dispatcher) · models_linear_tree (OLS, Ridge, LASSO,
│                             decision tree, random forest) · models_boosting (HGB, LightGBM, XGBoost, CatBoost) · evaluate · extra (round 2) · drift
│       ├── run_compare (comparison, nested tuning) · run_post (weights, intervals, segments, regions, importance) ·
│       │   run_improve (text, ensemble, re-tuning) · run_round2 (external price, coordinates) ·
│       │   run_diagnostics (train/validation, learning curves, hyperparameters, paired tests) · run_holdout (test) · report
│       ├── predictor.py      prediction for new listings (used by app.py)
│       └── tables/           one-off construction of lookup tables: external_prices · external_model · geocode · osm_streets · external_coords
└── docs/                     final report (HousePricePrediction_Group3.docx), data-stage report, decision log,
                              external data note, model plan and results, figures
```

**Code ownership.** The folders and files map one-to-one onto the six work packages of the team, so that no file has two owners:

| Work package | Files |
|---|---|
| Data collection | `src/collect/` |
| Cleaning and integration | `src/clean/`, notebooks 01, 02, 03 |
| Quality checks, EDA, pilot models, time analysis | notebooks 04, 05, `src/model_check/`, `src/external/` |
| Linear and tree models, comparison, diagnostics | `src/model/models_linear_tree.py`, `run_compare.py`, `run_diagnostics.py`, `data.py` |
| Boosting, features, ensemble, round 2 | `src/model/models_boosting.py`, `features.py`, `text_model.py`, `extra.py`, `run_improve.py`, `run_round2.py`, `src/model/tables/`, notebook 06 |
| Evaluation, intervals, segments, demo | `src/model/evaluate.py`, `run_post.py`, `run_holdout.py`, `drift.py`, `report.py`, `predictor.py`, `app.py`, notebook 07 |

`models.py` is only the dispatcher that the scripts call; the learners live in the two family files.

**Installation** (Python 3.10):
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Reproduction** (run from the project root):

| Step | Command / file | Notes |
|---|---|---|
| Cleaning | `notebooks/01`, `02` | needs raw data (not on Git) |
| Merge, checks, EDA | `notebooks/03` → `04` → `05` | runs from the cleaned data provided; notebook 05 takes 2–3 minutes |
| Download external data | `python src/external/download_hf.py` | about 2 GB; skip if using the provided `external_listings.parquet` |
| External data and time | `python src/external/build_external.py` → `time_index.py` → `time_forward_test.py` → `plot_time.py` | |
| Readiness check (exploratory) | `python src/model_check/readiness_check.py` | about 10 minutes |
| Official model, round 1 | `python src/model/run_compare.py` → `run_post.py` → `run_improve.py` → `run_improve.py --steps tune,final --space xgb_wide --round r2` → `run_holdout.py --seeds 0 1 2 3 4` → `report.py` | about 1.5 hours in total on a 40-core machine with `--n-jobs 5 --threads-per-fit 4`; on a 4-core machine use `--n-jobs 1` and expect several hours. Creates `model_final.joblib` (125 MB, not on Git) |
| Official model, round 2 | `python src/model/tables/external_prices.py` → `tables/external_model.py` → `tables/geocode.py` (Nominatim, 1 request/second, can be stopped early) → download Geofabrik's `vietnam-latest.osm.pbf` into `data/external/osm/` → `tables/osm_streets.py` → `tables/external_coords.py` → `run_round2.py` → `run_holdout.py --final data/processed/qc/model_round2_final.json --tag _r3 --seeds 0 1 2 3 4` → `run_diagnostics.py` → `report.py` | needs `data/external/hf/` (download_hf.py); the pre-built lookup tables (`ext_prior*.csv`, `ext_model.csv`, `geocode_*.csv`, `osm_streets.csv`) are on Git, so `run_round2.py` can be run directly; about 6 hours on a shared 40-core machine |
| Demo | `python src/model/predictor.py --build` (once, needs `model_final_r3.joblib` and `ext_model.txt` from the training machine) → `python src/model/predictor.py --demo` or `streamlit run app.py` | runs on a laptop, no GPU or network needed |
| Re-crawl | `python src/collect/crawl_nhatot.py --max-pages 1000 --max-items 50000 [--resume]`; `python src/collect/crawl_alonhadat.py --headless --resume` | Alonhadat uses Selenium + Chrome and may ask for verification |

If you see English values or numbers with `.0` when re-running a notebook, restart the kernel and run from the top.

---

## 8. Documents and references

**Project documents**
- [`docs/HousePricePrediction_Group3.docx`](docs/HousePricePrediction_Group3.docx): **final report** (English): problem, data, method, results of both rounds, demo, source code, difficulties, conclusion.
- [`docs/decision_log.md`](docs/decision_log.md): decision log, 85 decisions (chose A, not B, and why), anti-leakage rules, defence question set.
- [`docs/external_data_and_time.md`](docs/external_data_and_time.md): external data and time analysis note: external data, old/new addresses, time analysis.
- [`docs/cleaning_integration_report.md`](docs/cleaning_integration_report.md): cleaning and integration report.
- [`docs/experiment_plan.md`](docs/experiment_plan.md): experiment plan, rules for autonomous decisions and deviations from the plan.
- [`docs/model_results.md`](docs/model_results.md): all tables and figures of the modelling stage (generated automatically from `data/processed/qc/model_*.csv`).

**Data sources.** Alonhadat; Nhà Tốt/Chợ Tốt (public API); Hugging Face: `tinixai/vietnam-real-estates`, `MikeGreen2710/s1`, `QuangHoDev/removed_outliers_data`, `QuangHoDev/go-vap-data`; Kaggle: *Vietnam Housing Dataset 2024*, *House Pricing Ho Chi Minh City*. Licences of the individual sets have not been checked; the data is used for educational purposes only.

**Libraries.** pandas, numpy, scipy, scikit-learn, pyarrow, matplotlib, requests, BeautifulSoup4, Selenium, nbclient/nbformat/ipykernel (see `requirements.txt`). The cleaning, merging and analysis code was written by the team.
