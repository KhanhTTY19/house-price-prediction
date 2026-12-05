# External data, old/new address handling and analysis of the time factor

> This document records **everything we did, why we chose that way instead of another, the measured results and the limitations**, so that we can answer the question "why A and not B?".
> **Data version 2 (5 December 2026):** the "our own window" figures were refreshed (26282 listings × 76 columns), see section 9; the figures about external sources are unchanged.
> Source code: `src/external/` (4 files). Data: `data/external/` (input), `data/processed/external_listings.parquet` (combined table), `data/processed/qc/time_*.csv` (results).
> Decision ids continue `decision_log.md` (D01-D54): here they are **D55-D63**.

---

## 0. Summary

1. **Our instructor allowed us to use additional existing data as support.** We gathered 5 external sources (≈ 1.6 million house listings in total after cleaning) plus our own crawled data, and assembled them into three time windows: **2023-04/2024**, **06/2025-03/2026**, **10-11/2026**. The gaps **05/2024-05/2025** and **04-10/2026** have no listing-level data anywhere (we searched Hugging Face, Kaggle, GitHub).
2. **Addresses:** the old data (and `tinixai` even after 01/07/2025) uses *old province/district/ward*; our crawled data has *new wards* but still keeps the *old district* (`district_old`). The shared spatial key is **new province | normalised old district**; wards are **not** used across periods because no official old→new ward table is used (in the Nhà Tốt data the relation is many-to-one, section 9). Key coverage after processing: 98.7-100%.
3. **Time does affect prices, but it should be used as a "price drift adjustment", not as a raw feature.** Within a single source (`tinixai`, 10 continuous months), prices controlled for area, size and position **rose +14.1% in Hà Nội and +4.9% in Ho Chi Minh City** (06/2025→03/2026). Forward test: without time the model is **biased −7.1% (Hà Nội)**; the trend adjustment brings the bias to **+0.7%**, while the median error only drops from 18.45% to 18.30% (accuracy almost unchanged, because the noise between houses is far larger than the price drift).
4. **Price indices cannot be chained across windows from different sources:** the jump between windows mixes real price change with source differences (not separable). Trends are interpreted *within each window* only.

---

## 1. Context

Message from our instructor (Thân Quang Khoát): the team should pay attention to the time factor; we asked about three options: (a) combine our crawled data with existing 2020-2026 data sets, (b) use only the November 2026 data and compare the trend with market reports, (c) something else; the instructor replied: *"you may use additional existing data as support"*.

Our understanding and decision: use **both**. External data to *measure* the time trend, while the main model is still trained on our own homogeneous data. The reason is in D55.

Why not "pool everything into one training table and add a time variable": (i) the sources differ, so the `year` column would be confounded with `source` and `region`; (ii) decision trees cannot extrapolate in time; (iii) macro variables (interest rates, pandemic) are constant within each month, so with ~8 weeks of data they carry no information.

---

## 2. Data sources

| Source | Raw rows | Actual period | How it is used | Notes / reason |
|---|---:|---|---|---|
| **tinixai/vietnam-real-estates** (Hugging Face, fetched via the parquet API) | 3500744 (1905178 kept: houses, villas, shophouses) | 01/06/2025 - 30/03/2026, **continuous month by month** | Main window for measuring the trend | Complete columns: province/district/ward/street, price, area, floors, frontage, access road, posting date. Apartments and land dropped because they are a different problem. |
| **MikeGreen2710/s1** (Hugging Face) | 800000 | 02/2023 - 04/2024 | Old window | No numeric type/price/area columns: only text and an entity list → must be extracted by rules (section 4.2). |
| **crawl_data.csv** (provided by a teammate) | 9988 | 09/2022 - 12/2023, Ho Chi Minh City only | Small window, used to check source bias | Mixed with door/service advertisements; price mixes units (tỷ/triệu/VND/"TT"). |
| **vietnam_housing_dataset.csv** (Kaggle 2024) | 30229 | 2024, **no date column** | One block "2024, month unknown" | Price in billions; old-style addresses. |
| **HousePricingHCM.csv** | 1363 days | 01/2017 - 06/2022, Districts 1-9 | Long-term reference series | Unit **unverified** → used only as an *index* normalised to 2017Q1 = 100, levels not compared with other sources. |
| **QuangHoDev/removed_outliers_data** and **go-vap-data** | 12667 and 4359 | 11-12/2025, Ho Chi Minh City | **Not used for time yet**; kept for the coordinate experiment | Has `lat/lng` and distances to the centre/airport. |
| **house_data_hcm.csv** | 40000 | no date | **Dropped** | `Land_Value = Area × Land_Price/1000` holds for 99.9% → derived column; `Frontage` repeats values (4.0 appears 5077 times), mixed with apartments; source cannot be verified → suspected synthetic/augmented data. |
| **House_data.xlsx** | 4386 | no date | **Dropped** | Ho Chi Minh City only, no date, few rows, adds nothing to the time axis. |
| **Our own crawled data** (Nhà Tốt + Alonhadat) | 26282 | 11-12/2026 (99% of Nhà Tốt listings between 02/11 and 05/12/2026) | Latest window | Decision already made in D53: no time variable in the main model. |

Final time coverage:

```
2017──2022 (HCM index series) │ 2023-02──2024-04 (s1) │ ░ gap 05/2024-05/2025 ░ │ 2025-06──2026-03 (tinixai) │ ░ gap 04-10/2026 ░ │ 2026-10──11 (our data)
```

Searched: Hugging Face, Kaggle, GitHub (repository search API), Apify crawls (only current listings, and they may violate the source sites' terms → not used). No source covers the two gaps. Staying honest: **the report must state this limitation clearly**.

---

## 3. Handling old / new addresses (a teammate's question)

### 3.1 Administrative background
- **Resolution 202/2025/QH15**: 63 provinces/cities → **34** (effective 12/06/2025); from **01/07/2025** the district level is abolished (two-tier local government); wards/communes merged (several old wards → one new ward; a few old wards split).
- Earlier, on **01/01/2021**: Quận 2, Quận 9 and Quận Thủ Đức (Ho Chi Minh City) merged into **Thành phố Thủ Đức** (Thủ Đức City).

### 3.2 Which address version each source uses (measured, not guessed)
| Source | Province | District | Ward |
|---|---|---|---|
| Our crawled data | **new** (34) | **old** (`district_old`, e.g. "Quận Tân Bình") | **new** ("Phường Bảy Hiền") |
| tinixai (including after 07/2025) | **old** (63 provinces: "Bình Dương", "Bà Rịa - Vũng Tàu"…) | old ("Thủ Đức", "12", "8") | old ("Phúc Diễn", "5") |
| s1, Kaggle 2024, crawl_data | old | old | old |

Key check: in `tinixai`, the share of wards written as numbers (e.g. old-style "Phường 5") **does not fall** after 07/2025 (20.8% → 24.1%) and all 63 provinces are present → the source sites kept the old structure until 03/2026. Therefore **the posting date cannot be used to guess whether a listing uses the old or the new address**.

### 3.3 Decision: shared spatial key (D56)

```
spatial_key = NEW PROVINCE | normalised OLD DISTRICT
```
- **Province:** the old→new mapping is a *deterministic function* (each old province belongs to exactly one new province) → applied exactly with the 63→34 table (`NEW_TO_OLD` in `address.py`, with an `assert` for exactly 34 provinces and 63 old provinces). Examples: Bình Dương and Bà Rịa - Vũng Tàu → Hồ Chí Minh; Hà Nam, Nam Định → Ninh Bình.
- **District:** district names **do not change** in the data (even our crawled data keeps the old district) → only text normalisation is needed: drop the prefixes (Quận/Huyện/Thị xã/Thành phố/Q./H./TP.), strip diacritics for matching, "Quận 12"/"12"/"Q.12" → `12`.
- **Ward:** **not used across periods** (D56). Reason: there is no official machine-readable old→new ward table in the project and guessing would assign wrong locations (in the Nhà Tốt data the relation is many-to-one, section 9; a table could be built from it, which was not done). Wards are used only *within one period* (e.g. our crawled data).

### 3.4 Why this key and not another option

| Option | Problem | Conclusion |
|---|---|---|
| Convert everything to the **new** address (province + new ward) | Needs a complete old→new ward table (not available as an official table); old data has no new wards → random assignment or lost rows | No |
| Convert everything to the **old** address (province + district + old ward) | Our crawled data only has *new* wards; old wards cannot be recovered | No |
| Use **province** only | Too coarse: within the same city, the area explains ≈70% of the variance in price/m² (EDA result) | No |
| **New province + old district** (chosen) | Both groups of data have it; 98.7-100% match | **Chosen** |

### 3.5 Rules for splitting addresses from strings (s1, Kaggle 2024)
- s1: `"Đ.Cát Linh, P.Cát Linh, Q.Đống Đa, Hà Nội"` → province = last part; district = the part starting with Quận/Q./Huyện/H./Thị xã/TX./Thành phố/TP.; ward = the part starting with Phường/P./Xã/Thị trấn. Two exception patterns were encountered and handled: (a) district written **without a prefix** ("Phường Trung Hòa, Cầu Giấy, Hà Nội") → take the part right after the ward; (b) stray dots (".Quận 1") → strip leading/trailing dots. Before the fix, 23% of s1 rows lost the district; after the fix, under 1%.
- Kaggle 2024: `"..., <ward>, <district>, <province>"` (district without prefix) → take the last three parts; drop stray dots ("Hà Nội.").

### 3.6 The 2021 boundary change: Thủ Đức (D58)
Discovered through the match-rate check: s1 and crawl_data still record "Quận 2", "Quận 9", "TP. Thủ Đức - Quận 2", while Nhà Tốt (our data) records "Thành phố Thủ Đức". Before the fix, about 1700 rows of s1 and crawl_data (mainly "Quận 9" 758+304, "Quận 2" 405+76, "TP. Thủ Đức - Quận 2/9" ~160) did not match. Rule: within HCM, `2`, `9` and `thủ đức` all → key `Hồ Chí Minh|thu duc`. After the fix: s1 matches 99.2%, crawl_data 100%.

### 3.7 Key coverage (measured)
Share of rows whose key matches a district present in our crawled data: crawl_data 100%, s1 99.2%, Kaggle 2024 98.7%, tinixai 97.6% (the unmatched part is mainly districts with no listing in our crawled data, or wrongly written prefixes such as "Tx.Sa Pa"). This is **coverage**, not accuracy: there is no ground truth to measure the accuracy of district assignment.

### 3.8 When a user enters a *new* address in the demo app
Our crawled data has both the *new ward* and the *old district*, so a **new ward → old district table can be learned** from the data itself: of 645 new wards, **603 (93.5%)** correspond to **one** old district only; by listing count, 85.8% of listings lie in unambiguous wards. Ambiguous wards are usually new wards assembled from several old districts (e.g. Phường Gia Định: 3 districts). → This table only covers the 27 provinces present in the data. Not done yet; added to the to-do list.

---

## 4. Cleaning and integration (one combined table)

Code: `src/external/build_external.py` → `data/processed/external_listings.parquet` (log: `qc/external_build_log.csv`).

### 4.1 Common schema
`source, window, posted_date, province_raw, province_new, district_raw, district_key, property_group, frontage_type, price_vnd, area_m2, ppm2_vnd, floors, bedrooms, bathrooms, frontage_m, road_width_m`. Columns that exist only in some sources are left empty (not filled with 0).

### 4.2 Steps and reasons (row funnel)
Common thresholds (kept identical to the main table's cleaning so results are comparable): price ≥ 100 million, area ∈ [10; 5000] m², price/m² ∈ [1 million; 2 billion].

| Source | Step | Before → After | Reason |
|---|---|---:|---|
| tinixai | has a posting date | 1905178 → 1894780 | Without a date it cannot be placed on the time axis |
| tinixai | **drop reposts** (key: province, district, ward, street, price, area, floors, bedrooms; keep the first) | → 1417118 (−25%) | The same house is reposted many times; if all are kept, slow-selling houses are counted several times and the index is biased towards hard-to-sell houses |
| tinixai | price/area thresholds | → 1330800 | As in the main table |
| s1 | drop apartments/land/rentals based on the **start of the text** | 800000 → 678972 | No type column, so it must be guessed from the first 200 characters (heuristic; a few may be missed or misclassified) |
| s1 | usable posting date | → 629272 | Real dates `dd/mm/yyyy`; "Hôm nay" (today) = update date, "Hôm qua" (yesterday) = update date − 1; mixed-in labels such as "Sổ hồng" are rejected |
| s1 | price **and** area unambiguous | → 251379 | Accepted only when the entity list has exactly one valid value (prices per m² or per month rejected; two prices differing by >5% rejected; two different areas rejected). We accept losing 60% of rows so that we **do not have to guess** (D63) |
| s1 | drop reposts (address, price, area) | → 227235 → 226309 after thresholds | as above |
| crawl_data | keep house-like titles | 9988 → 7430 | File mixed with door/service advertisements |
| crawl_data | drop reposts → thresholds | → 6954 → 5850 | |
| Kaggle 2024 | thresholds | 30229 → 30223 | |
| Our crawl | - | 26282 | Already cleaned in notebooks 01-03 |

Why **crawl_data prices** use a magnitude rule: the column mixes units. 0.3-500 → billions; 500-500000 → millions; ≥ 1 e8 → VND; the rest (including "TT" = negotiable) → dropped. Risk: some prices in "500-1000" could be millions or billions; accepted because the price/m² threshold later removes most implausible cases.

### 4.3 The "position on the street" flag (`frontage_type`)
Available in every source through the **title**: "hẻm/ngõ" (alley: hẻm, ngõ, kiệt, ngách, hxh) takes priority over "mặt phố" (street-front: mặt phố/mặt tiền/mặt đường/mt); otherwise empty. Used instead of the property type because s1 has no type column. Limitation: if the title says nothing, the flag is empty (about half of the listings).

---

## 5. Time analysis method

### 5.1 Monthly hedonic price index (D60)
Code: `src/external/time_index.py`. For each city (Hà Nội, Ho Chi Minh City):

```
log(price/m²) = district effect (FE) + b1·log(area) + b2·log(area)² + alley + street-front + villa/shophouse + month effect
```
Month coefficient → `exp − 1` = % price change **in the same area, same house size, same position** relative to the base month (06/2025). Solved by sparse least squares (`scipy lsqr`); each month needs ≥ 300 listings in the city; each district ≥ 30 listings. The 95% confidence interval is **approximate** (σ_residual/√n, ignoring the error of the district effects) and therefore narrower than reality.

**Why not the raw median price/m²?** The raw median mixes in *composition*: a month with more listings in expensive districts shows a higher median even if prices did not change. Measured on tinixai: Ho Chi Minh City raw median −0.8% but controlled index +4.9% (Figure 2). In Hà Nội raw +15.5%, controlled +14.1%. We had already learned this lesson with the price gap between our two crawled sources (a composition effect).

**Why hedonic dummies and not "repeat sales"?** The data does not follow the same house over several points in time (and we deliberately dropped reposts). Monthly dummies are the standard approach when only cross-sections are available.

### 5.2 Forward test: does time help prediction? (D61)
Code: `src/external/time_forward_test.py`. On **tinixai** (same source; Hà Nội + Ho Chi Minh City): train on 06-12/2025, test on 01-03/2026 (strictly later). Model: HistGradientBoosting (district as a categorical variable; log area, floors, bedrooms, bathrooms, frontage, access road, alley/street-front, villa).
- **S0:** no time information.
- **S1:** subtract the trend from the target; trend = a straight line fitted to the hedonic index **on the training months only**, extrapolated to the test months (feasible in practice).
- **S2 (oracle):** uses the actual index of the test month; an upper bound, not usable in practice.

Why we do **not** add "month" as a numeric feature for trees: trees do not extrapolate; the test months lie outside the training range, so predictions are "frozen" at the last level. Hence the *detrending* approach.

---

## 6. Results

### 6.1 Monthly price index (Figure 1: `docs/figures/time_index.png`)
Within **the same source** (reliable):

| Window | Hà Nội | Ho Chi Minh City |
|---|---|---|
| tinixai, 06/2025 → 03/2026 (9 months) | **+14.1%** (≈ +1.5%/month, fairly steady rise; peak +15.2% in February) | **+4.9%** (≈ +0.5%/month; peak +10.2% in February, then falling) |
| s1, 02/2023 → 04/2024 (14 months) | −44.1% → −32.1% relative to 06/2025, i.e. **+21.5%** | very noisy: −10.8% … −29.6% … −14.1%, swings of 10-15 points between adjacent months, so **not reliable month by month** (volume changes sharply by crawl batch) |
| Our crawl, 11 → 12/2026 (version 2) | −2.5% → −12.8% (n=1962, 380; wide confidence interval) | −0.9% → −4.4% |

The `HousePricingHCM` series (index, 2017Q1 = 100; unit unclear): median of 9 districts **≈ 212 in 2022Q1** (roughly 2.1× over 5 years), Quận 1 ≈ 249, Quận 7 ≈ 289; fast growth 2017-2019, flat from 2020. Used only to describe the long-term shape.

**Not interpretable:** the jumps between windows (e.g. Hà Nội −32.1% in 04/2024 → 0% in 06/2025, or tinixai +14.1% in 03/2026 → our crawl −0.9% in 11/2026), because they are *real price change + source differences*, which cannot be separated with the available data.

Source-bias test: Ho Chi Minh City, two independent sources in the same months (s1 and crawl_data, 11/2022-12/2023): the median gap is only **−2.8%**, but month by month it swings from −11% to +26% → the source gap **is not estimated precisely; we conservatively assume at least ±10%**. This is also consistent with the 1.15-1.46× gap measured between Nhà Tốt and Alonhadat in our crawled data.

External cross-check (original figures not verified by us): Batdongsan reported asking prices in Hà Nội rising about 39% in 2024 and 13% in 2025 ([The Star](https://www.thestar.com.my/business/business-news/2025/10/10/property-market-remains-resilient)). The +14.1% over 9 months in tinixai is **of the same order** as the 13% for 2025 and does not contradict it; but the source and method differ, so this counts only as a plausibility check, not a confirmation.

### 6.2 Forward test (table `qc/time_forward_test.csv`)

| City | Model | Median % error | Share within ±20% | Median bias (log) |
|---|---|---:|---:|---:|
| Hà Nội | S0 no time | 18.45% | 53.4% | **−7.1%** (underestimates) |
| Hà Nội | S1 extrapolated trend | 18.30% | 53.8% | **+0.7%** |
| Hà Nội | S2 oracle | 18.23% | 53.9% | +0.6% |
| Ho Chi Minh City | S0 | 17.24% | 56.2% | −4.5% |
| Ho Chi Minh City | S1 | 17.08% | 56.4% | −2.5% |
| Ho Chi Minh City | S2 oracle | 17.11% | 56.4% | −0.6% |

Reading the results: (1) when prices are rising, a model that does not know the time **always underpredicts** (Hà Nội 7%); the trend adjustment removes the bias almost completely; (2) **per-house accuracy is almost unchanged** (down 0.15 percentage points): the noise between houses (same district, same area, still large differences) is far larger than a price drift of 1-2%/month; (3) S1 is close to S2 in Hà Nội → a linear trend from the past is good enough for 3 months; in Ho Chi Minh City the real trend is not linear (peak then fall), so S1 is still biased −2.5%.

Secondary check: train on tinixai, then predict **our crawled listings of 11-12/2026**: median error 22.4% in Hà Nội and 18.0% in Ho Chi Minh City, predictions higher than reality by 6.8% and 3.0% (data version 2). This test **mixes two changes** (different source + 8 months apart), so it cannot be used to conclude anything about time alone.

Note on comparison: the error here (17-18%) is higher than the experimental model on our crawled data (16.1%) because tinixai lacks the legal status, direction and description-derived features.

### 6.3 Conclusion for the question "should time go into the model?"
- **Yes, as a price drift adjustment**: the main model predicts "the price at crawl time"; when applied at another time, multiply by the monthly index ratio (e.g. Hà Nội ≈ +1.5%/month, Ho Chi Minh City ≈ +0.5%/month based on 2025-2026 data). This is **only reliable within 1-3 months and must come with an uncertainty range**.
- **Do not add the month as a raw feature** (trees do not extrapolate; the main data spans only 8 weeks).
- **Do not promise lower per-house error**: the benefit is removing systematic bias, not accuracy.
- Macro variables (interest rates, pandemic, supply and demand) **still cannot be used** as features: there are only 3 disjoint windows, one value per window → their effects cannot be separated. Use them at the level of *qualitative explanation* in the report, cross-referenced with market reports.

---

## 7. Limitations (to be written plainly into the report)

1. **Two gaps**, 05/2024-05/2025 and 04-10/2026, with no listing-level data.
2. **Source differences cannot be separated** from real price movements when comparing across windows; the index is only reliable *within* each window.
3. **s1** needs price/area extracted from text by rules; only 40% of rows with unambiguous information are kept; type filtering uses the first 200 characters, so apartments/land may slip through; the monthly index is noisy.
4. **The spatial key stops at the old district level**: wards are not used across periods; there is no official new ward→old district table (one could be learned from our crawled data, 93% of wards unambiguous, 27 provinces only).
5. **Approximate confidence intervals**, narrower than reality; no bootstrap yet.
6. **Asking prices**, not transaction prices; the first posting's price is used (reposts dropped, so later price cuts are not reflected).
7. `HousePricingHCM` has an unclear unit and provenance.
8. The forward-test model has no hyperparameter tuning and a single random seed.
9. The number of reposts dropped (−25% of tinixai) depends on the identification key (province, district, ward, street, price, area, floors, bedrooms). Other keys were not tried. We measured the effect of dropping vs. keeping reposts on the 06/2025→03/2026 index: Hà Nội +13.4% (kept) vs +14.1% (dropped); Ho Chi Minh City +6.3% vs +4.9%. The trend conclusion does not change, but Ho Chi Minh City is more sensitive (1.4 percentage points).

---

## 8. Decisions

| Id | Decision | Short reason |
|---|---|---|
| D55 | External data is **not** mixed into the main model's training rows; used for a separate time analysis | Different sources → year confounded with source; trees do not extrapolate |
| D56 | Shared spatial key = new province \| normalised old district; wards not used across periods | Both groups of data have it; no official ward table (relation is many-to-one in the Nhà Tốt data, D94) |
| D57 | Old→new province mapping by the 63→34 table (Resolution 202/2025/QH15) | Deterministic, exact |
| D58 | Merge Quận 2, Quận 9, Thủ Đức → "Thủ Đức" | Merged 01/01/2021; old/new data record it differently |
| D59 | Drop reposts, keep the first | Avoid counting one house several times; index on the first asking price |
| D60 | Price index = hedonic monthly dummies per city, not the raw median | Controls for composition (measured: Ho Chi Minh City raw −0.8% vs adjusted +4.9%) |
| D61 | No chaining of indices across windows from different sources; time used as a drift adjustment, not a raw feature | Source gap ≥ ±10%; trees do not extrapolate |
| D62 | Drop `house_data_hcm.csv` and `House_data.xlsx` | Derived columns / suspected synthetic; no dates |
| D63 | s1: keep only rows with unambiguous price and area | Better to lose rows than to guess |

---

## 9. Likely questions

**Q: Why not convert everything to the new address (34 provinces, new wards)?** The old data (2023-2026 from external sources) has no new wards, and no official old→new ward table is available. Doing it requires a lookup table; guessing would assign wrong locations. New province + old district covers 98.7-100% and is enough to control for area (area explains ≈70% of the variance).

**Q: Do tinixai listings after 01/07/2025 use the new address?** No: the share of numbered (old-style) wards does not fall after 07/2025 and all 63 provinces are still present. Measured, not assumed.

**Q: Why does the s1 index for HCM jump around while Hà Nội is smooth?** s1 volume in Ho Chi Minh City changes sharply from month to month (e.g. 11979 listings in September and 1241 in December 2023). The cause has not been verified; most likely the listing mix (property type, writing style) changes by crawl batch, and the approximate confidence interval does not reflect this error. We therefore use s1 only for the overall trend (Hà Nội +21.5% over 14 months), not month by month.

**Q: Why are our crawled prices of 11/2026 lower than tinixai of 03/2026?** Two possibilities that cannot be separated: prices fell from early 2026, or the Nhà Tốt source is lower than tinixai's sources. We have no data from both sources at the same time to tell them apart.

**Q: Does adding time make the model more accurate?** Not noticeably (median error down 0.15 percentage points), but it removes the −7.1% systematic bias (Hà Nội) when prices are rising.

**Q: Why not use interest rates or the pandemic as variables?** Only 3 disjoint windows, one macro value per window → the model cannot separate them; in addition, macro variables are correlated with the trend. Used only for qualitative explanation.

---

## 10. Files and how to run

```
src/external/address.py          63→34 table, province/district normalisation, address splitting, spatial key
src/external/build_external.py   builds the combined table (row funnel in qc/external_build_log.csv)
src/external/time_index.py       monthly hedonic index, source bias, HousePricingHCM series
src/external/time_forward_test.py forward test S0/S1/S2
src/external/plot_time.py        figures docs/figures/time_index.png, time_raw_vs_adjusted.png
data/processed/external_listings.parquet   combined table
data/processed/qc/time_index_hanoi.csv, time_index_hcm.csv, time_raw_vs_adjusted.csv,
                  time_source_bias.csv, time_hcm_official_series.csv, time_forward_test.csv
```
Run in order: `build_external.py` → `time_index.py` → `time_forward_test.py` → `plot_time.py`. Requires the data in `data/external/hf/` (downloaded with the Hugging Face parquet API). Libraries reused: pandas, numpy, scipy (lsqr), scikit-learn (HistGradientBoostingRegressor), matplotlib, pyarrow.

## 9. Data version 2 (December 2026): our own window and the coordinates

**Our own window.** "Our crawl" is now 26282 listings (Nhà Tốt 24241, Alonhadat 2041): `posted_date` of Nhà Tốt runs from 07/10 to 05/12/2026 (99% between 02/11 and 05/12), Alonhadat from 03/12/2025 to 05/12/2026 (99.5% in 11-12/2026), about 8 weeks (59 days) in the EDA. The window key in the tables is still called `ours_2026_11` although it now contains December 2026. Recomputed with the new data (`src/external/build_external.py`, `time_index.py`, `time_forward_test.py`):

| Window | Hà Nội | Ho Chi Minh City |
|---|---|---|
| tinixai, 06/2025 → 03/2026 | **+14.1%** (unchanged) | **+4.9%** (unchanged) |
| Our crawl, 11/2026 vs 06/2025 | −2.5% (n=1962) | −0.9% (n=12554) |
| Our crawl, 12/2026 vs 06/2025 | −12.8% (n=380; wide interval) | −4.4% (n=6808) |

These last rows compare **two different sources** (our crawl vs tinixai), so they mix the source gap (at least ±10%, section 6.1) with real price movements and must not be read as a price fall. The forward-in-time test on tinixai is unchanged (Hà Nội: no time information 18.45% → trend-adjusted 18.30%, bias −7.1% → +0.7%; Ho Chi Minh City 17.24% → 17.08%). The secondary check "train on tinixai, predict our listings" now gives median errors of **22.4%** (Hà Nội, predictions 6.8% too high) and **18.0%** (Ho Chi Minh City, 3.0% too high); it still mixes the source and the time change.

The EDA time test on our own data (notebook 05, Q8-Q9b), re-run on the new table: Spearman(posting date, price residual) = 0.005 (p = 0.43), still no drift. Training on the older listings and testing on the newest 20% (03-05/12/2026, 5257 listings): median APE 15.4% against 14.7% for a random grouped split, bias +3.4%; adding the posting date as a variable gives 15.3% (no real gain). 17.3% of the listings that have a first posting date were refreshed more than 7 days after it; 18.2% of the Nhà Tốt listings changed price, 80% of those are reductions (median −5.6%).

**Coordinates.** Nhà Tốt coordinates come from the API (99.98% of the listings); Alonhadat coordinates are an OpenStreetMap geocode of street + district, verified against Nhà Tốt coordinates (D86-D92; `README.md` section 2.6). The tinixai, s1 and Kaggle data have no coordinates; the file `data/external/alonhadat_geocode_osm.csv` is the geocode cache (© OpenStreetMap contributors, ODbL).

**Ward correspondence.** Nhà Tốt gives both the old and the new ward of every listing, which allows a measurement that was missing when D56 was written: all 1383 old wards map to exactly one new ward, and 42% of the 645 new wards come from a single old ward (median 2, maximum 9). The relation is many-to-one in the observed data, not many-to-many (D94). A new-ward → old-district table can also be learned from our data: 603 of 645 new wards (93.5%) correspond to a single old district (85.8% of the listings lie in such wards).
