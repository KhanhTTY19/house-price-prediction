# Decision log: why we did it way A and not way B

> **Data version 2 (5 December 2026).** The headline figures of this document were refreshed for the extended data (Nhà Tốt re-crawled with coordinates, Alonhadat topped up): **26282 listings × 76 columns**, see the appendix at the end and `README.md` section 2.6. Any other figure that is not mentioned in that appendix may still be a version-1 value (23139 listings × 68 columns); `data/processed/qc/*.csv` and the executed notebooks are authoritative.
> Purpose: so that you **know the whole process and can answer "why did you do it that way?"**. Every decision follows the same template:
> **Context (what the data shows) → Chosen (A) → Not chosen (B, C) → Why → Trade-offs/risks → Where the evidence is → If asked, the short answer.**
> Companion documents: `cleaning_integration_report.md` (progress and results report), `data/processed/data_dictionary.csv` (column dictionary), `data/processed/qc/*.csv` (evidence tables), `notebooks/01…04` (runnable code).

## Table of contents
1. [The big picture](#1-the-big-picture)
2. [Reading and critiquing the post-lab-2 feedback](#2-reading-and-critiquing-the-post-lab-2-feedback)
3. [Decision log D01-D54](#3-decision-log)
4. [Rules against label leakage when modelling](#4-rules-against-label-leakage-when-modelling)
5. [Mapping to the lectures](#5-mapping-to-the-lectures)
6. [Things we got wrong at first and fixed](#6-things-we-got-wrong-at-first-and-fixed)
7. [Defence questions and short answers](#7-defence-questions-and-short-answers)
8. [File map](#8-file-map)

---

## 1. The big picture

```
crawl (src/collect)           →  data/raw/*.csv            (NEVER edited, treated as a staging table)
        │
        ▼
01_clean_alonhadat ┐
02_clean_nhatot    ┘  share src/clean/common.py + text_features.py
        │             → data/processed/{alonhadat,nhatot}_clean.csv  + *_cleaning_log.csv
        ▼
03_merge  (reconcile administrative-unit names, remove cross-source duplicates, attach groups and outlier flags)
        │             → housing_merged.csv (26282 × 76) + data_dictionary.csv + merge_log.csv
        │             → src/clean/add_extra_fields.py adds the 8 columns of coordinates and poster type (D86-D91)
        ▼
04_quality_checks   (EDA in service of cleaning: evidence for every decision)
                      → qc/*.csv  +  docs/figures/*.png
        ▼
(next) formal EDA → modelling
```

**The relation between the steps is a loop, not a straight line** (matching the *insight-driven DS methodology* diagram in the L3 slides: the arrow goes back from *exploration* to *cleaning/collection*). This happened many times in practice: the checks in notebook 04 made us **change decisions we had already made** (section 6).

**Numbers to remember (data version 2):** 26916 raw listings → 26282 listings after merging (Alonhadat 2041, Nhà Tốt 24241); 76 columns; 74% Hồ Chí Minh City; 92% Nhà Tốt; median price 5.9 billion VND; price skewness 15 → 0.3 after log. (Version 1: 23822 raw → 23139, 68 columns.)

---

## 2. Reading and critiquing the post-lab-2 feedback

We read the feedback, re-read the lab notebook (`Laboratory_Session_2_Data_Preprocessing.ipynb`) and the L3/L4 slides. Conclusion: **the feedback is right on most points, but 5 points need adjusting when applied to the house-price problem**, and 2 points hit real weaknesses of our own pipeline (so we write them down plainly).

### 2.1 Points we AGREE with (and have done or adopted)

| Point in the feedback | What we did |
|---|---|
| EDA first to know what to clean, then EDA again after cleaning to answer the price questions | This is exactly the structure 01-02-03 (clean) → 04 (check with EDA) → formal EDA. The L3 slides draw this loop explicitly |
| An audit table for the three columns price, area, location (dtype, actual values, % missing, problems) | **Added**: notebook 04 section A0 (`qc/A0_key_columns_audit.csv`). A good idea that we had not split out as a separate table at first |
| One row = one **listing**, not one house; the target variable is the **asking price** | Named correctly everywhere (`price_vnd` = asking price). We have `listing_uid`; we have `house_group_id` for the "one house, many listings" part |
| Convert "3,5 tỷ" (3.5 billion) / "80 m²" to numbers, unify units | Functions `parse_price_alonhadat`, `parse_area`; units moved into column names |
| Price per m² is for EDA, **not put into X** when predicting total price (leakage) | Agreed and extended: section 4 lists the *other* columns that also leak |
| Missing/0/out-of-range: look at house type, area, price per m² to tell a "special house" from "a typo" | Exactly how we treated the distribution tails: sample both ends, re-open the titles, **do not delete** real central frontage houses (D20, D48) |
| Ordinal vs nominal encoding: do not assign district A=0, B=1, C=2 | Correct; but see 2.2 (cardinality) |
| Z-score matters for KNN/Ridge, trees do not need it; z-score does not fix a skewed distribution | Agreed; in addition: price is skewed (skew 15), so log first, then z-score if needed |
| Split train/test **before** learning preprocessing parameters (median for imputation, category lists for encoding, mean/std) | Fully agreed; we deliberately did **not** impute/encode/scale in the cleaning step, leaving it to the modelling step (D31, D32) |

### 2.2 Points that need ADJUSTING or PUSHING BACK on when applied to our data

**(a) "One-hot encode district/house type if the number of groups is moderate": right for house type, WRONG for detailed location.**
The data has 3 house types, 27 provinces, ≈ 600 new wards/communes, ≈ 6300 street names. One-hot `ward` gives > 600 columns, each with a few dozen listings, while there are only 23000 rows → very sparse, easy to overfit; one-hot `street` is infeasible. Alternatives: hierarchical grouping (province → `district_old` → ward), **target encoding inside the CV loop**, or tree models that handle categorical variables directly. Example from section 9.2 of the report: the price gap between the two sources almost vanishes when compared *within the same ward* → detailed location is the most important variable, so it cannot be handled carelessly by one-hot or dropped.

**(b) "Scale/encode with statistics and then apply to test", but we had two places that used the whole dataset.** This is our self-critique:
1. **Selecting 23/32 `txt_*` flags** (D41) used residual analysis on the *whole* dataset, including the price. This is *leakage in feature selection* (very small: only 9 weak binary flags dropped, R² almost unchanged 0.561 → 0.560), but in principle it **should be rerun on the train set only** when modelling, or left to a model with regularisation/CV to select.
2. **Per-province outlier flag** (`outlier_price_per_m2`, D48) computes IQR thresholds on the whole dataset. Since it is only a *flag* for filtering/analysis and does not go into the model, the leakage does not affect estimation; but if the flag is used to *drop rows from the test set*, the evaluation becomes more optimistic than reality. → Only drop outliers from **train**, keep test untouched.
The hard thresholds (price ≥ 100 million, price per m² ∈ [1 million; 2 billion], area ∈ [10; 5000]) are **business rules**, not learned from the data → no leakage.

**(c) "Two houses with the same area and price can still be two different houses": true, and we measured it.**
The cross-source duplicate rule (province + ward + street + price + area) can match wrongly. We checked with fields *not used in the rule*: in the 118 matched pairs, width agrees 95.5%, length 92.1% (the two sites enter these independently) → most are the same house. Floors/bedrooms agree only 77%/73% because the two sites count floors differently (with or without the ground floor). We did not use the description for checking because the two sides rewrite it in different words (median Jaccard similarity only ≈ 0.27). ≈ 5% may still be wrong; accepted. Details: notebook 04, section E2.

**(d) "Price per m² is a leaking column": other leaking columns are missing.**
We found more: `price_raw` (original price string), `outlier_price_per_m2` (computed from price per m²), target encoding by ward if not done inside CV. See the full list in section 4.

**(e) For Alonhadat/Nhà Tốt, "split X, y" is not enough: there is also the "one house, many listings" problem.** If we split randomly by listing, one house lands in both train and test and inflates the evaluation score. The feedback only says "split train/test first"; in practice the split must be **by group** (`house_group_id`). The lab used independent patients so it never hit this problem.

### 2.3 Remarks on the lab itself (to know what to "learn" and what "not to copy as is")

* The lab uses `LabelEncoder` on feature columns (`BP`, `Cholesterol`). `LabelEncoder` sorts **alphabetically** (the lab notes this too): `HIGH=0, LOW=1, NORMAL=2`, which contradicts the meaningful order LOW < NORMAL < HIGH. Applied to house prices this would be wrong: `legal_status` encoded alphabetically would give "Đang chờ sổ" < "Giấy tờ" < "Không có sổ" < "Sổ hồng…", which is meaningless. So we **define the order ourselves** (`legal_level` 0-3) instead of a blind `LabelEncoder`.
* The lab z-scores on the **whole** column (no train/test) for illustration; as the feedback says, a real project must `fit` on train and `transform` test.
* The lab has clean data; the missing/duplicate parts are toy examples. The house-price problem differs in that **the noise is semantic** (an empty cell is not 0; "tỷ/m²" is a typo; rental listings mixed in with sale listings), so it needs checking against the description text, not only `describe()`.

---

## 3. Decision log

> Notation: ✅ = chosen; ❌ = not chosen. "Evidence" points to the file/notebook to open and check.

### A. Collection and general principles

**D01 · Nhà Tốt: use the public listing API, do not scrape HTML page by page**
✅ Call `gateway.chotot.com/v1/public/ad-listing` (≤ 50 listings per call, ≥ 3 seconds between calls, sqlite checkpoint). ❌ Scrape detail pages; ❌ call endpoints that are not permitted.
*Why:* the API returns structured data (fast, stable, few parse errors), stays within the rate limit so there is little risk of being blocked or of hurting the server; seller-identifying fields are dropped up front. *Trade-off:* only the fields the API provides (photos deliberately dropped; coordinates were left out in the first crawl and are collected since data version 2, D86); categories come as numeric codes. *If asked:* "we used the proper public source, respected the limits, and avoided personal data."

**D02 · Keep the original API values in the raw file (codes), decode in the cleaning step**
✅ Raw keeps `house_type = 1…4`, `direction = 1…8`…; cleaning decodes. ❌ Decode at crawl time.
*Why:* the principle "raw is immutable, every transformation is reproducible and checkable"; a wrong decode at crawl time could not be fixed without crawling again. *Evidence:* `crawl_nhatot.py` (note at the top of the file), notebook 02 section 2.2.

**D03 · Alonhadat: split the summary block (price, area, address) at the end of the description**
✅ `split_description` in `crawl_alonhadat.py`; added a `requests` version alongside the Selenium version. *Why:* Alonhadat puts these key fields in a text block at the end of the description, not in separate tags. *Consequence:* price/area/address are **strings**, so the cleaning step must parse them (D15-D16, D34).

**D04 · Never edit `data/raw`; all outputs go to `data/processed`**
✅ Raw = staging table. ❌ Overwrite raw. *Why:* traceability; rerunning the notebooks gives the same result; before/after comparison.

**D05 · Notebooks + a shared Python module (`src/clean`)**
✅ Parse/normalisation functions live in `common.py`, `text_features.py`; the notebooks call and explain them. ❌ A separate copy in each notebook; ❌ scripts only, with no explanation.
*Why:* the two sources must follow **exactly the same conventions** (same way of normalising diacritics, streets, flags); writing it twice drifts easily → at merge time two identical value groups get split in two. Notebooks can present each step for the report. *Risk encountered:* the kernel kept an old module → added `importlib.reload` at the top of the notebook.

**D06 · English column names, units in the column name; categorical values stay in Vietnamese**
✅ `land_area_m2`, `price_vnd`, `width_m`; cells hold only numbers. Values such as "Nhà ngõ, hẻm" (house in an alley). ❌ Units inside cells ("80 m²"); ❌ translate values to English.
*Why:* cells with plain numbers can be computed on; the unit in the column name carries that information instead (your request, plus the lab stresses unit conversion). Vietnamese is kept because it is **the data as in the source**; a report reader can compare directly with the website.

**D07 · Numeric types: integers → `Int64` (no `.0`), decimals stay `float`**
✅ `tidy_types`: a float column where every value is integral is converted to `Int64` (nullable); CSV written with `float_format="%.10g"`. ❌ Leave every column as float (`6.0`); ❌ force int (loses nullability).
*Why:* price, floors, rooms, 0/1 flags are integers by nature; `.0` is a symptom of missing data (pandas casts int to float when NaN is present), not of the data itself. Area 52.5 m², width 4.5 m are true decimals so they stay. *Note:* when read back with pandas, an integer column with empty cells still shows as float → `convert_dtypes()`.

### B. Columns and structure

**D08 · Drop Nhà Tốt constant columns (`category_name`, `type`, `status`, `size_unit_string`)**
✅ Drop. *Why:* `nunique()=1` → cannot distinguish any listing. (As in your initial remark.)

**D09 · Drop `is_main_street`**
✅ Drop. ❌ Keep as a "street frontage" feature. *Why:* 49% missing **and contradictory**: 6933 "Nhà ngõ, hẻm" listings have `True`. Frontage information is already available cleanly in `house_type`. *Evidence:* cross-tab in notebook 02 section 3.

**D10 · Drop `street_number`**
✅ Drop. *Why:* 84% missing, and some cells contain **phone numbers** (`0372003968-0969988703`): useless and personal data at the same time.

**D11 · Drop Alonhadat's `chinh_chu`**
✅ Drop. *Why:* it is in fact not fully empty but has **14/2149** rows with `check` (0.7%), too few to carry signal. If "chính chủ" (sold directly by the owner) is needed, take it from the description (tried; the `txt_owner_direct` flag had no price signal so it was dropped too, D41). *Revised in data version 2:* the mark is restored as `is_owner_listing` and combined with Nhà Tốt's `company_ad`, because the team wanted it tested in EDA (D91).

**D12 · `feature_params` (JSON): unpack to verify and build the decode table, then drop**
✅ Unpacked 8 columns, compared each key with the existing column (97-100% agreement), used the text labels to build the code → label table. ❌ Keep the JSON; ❌ type the code table by hand; ❌ treat the JSON as new information.
*Why:* the JSON is just a repackaging; building the code table **from the data** avoids typos and lets us check uniqueness (each code ↔ exactly one label, 100% purity). *Evidence:* notebook 02 section 2.2.

**D13 · Keep `price_string` as `price_raw` (original price string)**
✅ Keep. ❌ Drop as redundant. *Why:* traceability (the principle "keep the original value when normalising"); allows re-checking an odd case without opening raw. *But:* `price_raw` contains the answer → **must not go into X** (section 4).

**D14 · Drop `original_price`, `price_diff`, `orig_list_time`**
✅ Drop. ❌ Keep as a "negotiation signal". *Why:* only Nhà Tốt has them (not comparable across sources) and they are **post-listing** information (later price cuts) → leak easily when predicting the asking price at listing time. *Trade-off:* loses a signal that could be useful for studying "initial vs current asking price"; if EDA needs it, it can be read back from raw.

### C. Price (target variable)

**D15 · "x triệu / m²" (x million per m²) → multiply by area**
✅ Total price = unit price × land area (6 listings). ❌ Treat as the total price; ❌ drop. *Why:* the titles agree (for example "250tr/m, dt 320 m²" gives 80 billion); treating it as a total would give a 250-million house for 320 m² of street frontage.

**D16 · "x tỷ / m²" (x billion per m²) → treat as the total price**
✅ (1 listing: "2,3 tỷ / m²", 51 m², title says "giá 2,3 tỷ", i.e. price 2.3 billion). ❌ Multiply to 117 billion; ❌ drop. *Why:* land does not sell for billions per m² at that level; cross-checked with the title.

**D17 · "Thỏa thuận" (negotiable) → drop the row (do not impute the price)**
✅ Drop 2 listings. ❌ Fill with the area mean/median. *Why:* this is the **target variable**; imputing the price means inventing labels and then letting the model "learn back" our own imputation. The L3 slides name "drop the record when the label is missing" as the standard approach for missing labels.

**D18 · Price < 100 million → drop**
✅ Drop 1 + 4 listings. ❌ Keep because "it might be real". *Why:* every listing below this level that we looked at was a typo or a rent (Nhà Tốt min 2.29 million; "50 triệu" (50 million) for 140 m² of beachfront is a rent or a typo). *Risk:* may drop 1-2 genuinely very cheap houses; a small number, logged.

**D19 · Drop Nhà Tốt listings with `is_price_not_valid = True` (205 listings)**
✅ Drop. ❌ Keep and flag. *Why:* the platform itself marks the price as invalid; this is the target variable, so we choose **only listings with trustworthy prices**. We looked at 12 flagged listings: most prices look *reasonable* (for example "Ngộp 8.5 tỷ giảm về 6.8 tỷ", a distressed sale cut from 8.5 to 6.8 billion, price just changed); so this flag is **not fully synonymous with a wrong price**. We still drop them because a label the platform judges unreliable is unreliable, and the cost is low (0.9% of the data). *Trade-off:* may lose some genuine listings; they could be kept and flagged if wanted.

**D20 · Hard thresholds on price per m² ∈ [1 million; 2 billion] instead of IQR alone**
✅ Hard thresholds for **obvious errors**, IQR only to **flag** (D48). ❌ Drop every point outside the IQR.
*Why:* we **opened every dropped listing**: > 2 billion/m² includes "599,999 tỷ" (actually 59.9 billion), "830 tỷ" for a 19.5 m² unit ("nhà nhỏ nhắn", a tiny house), "560 tỷ" for a single-storey house in Huế → input errors; < 1 million/m² is garden land of 1000-3300 m². The listings at 1.5-2 billion/m² (Phan Chu Trinh, Nguyễn Huệ, Pasteur) are **real** → kept. *Evidence:* `qc/D3_threshold_audit.csv`, `qc/D2_ppm2_tails_sample.csv`.

**D21 · No price transformation in the cleaning step; recommend predicting log(price)**
✅ Keep `price_vnd` as is. *Why:* skewness 15 → 0.3 after log (`fig_price_distribution.png`); transforming the target is a **modelling** decision (and the inverse transform must be remembered when reporting errors). Cleaning should not apply transformations that lose the original value.

### D. Area, dimensions, floors/rooms

**D22 · Nhà Tốt `size` = LAND area; price per m² uses land area for both sources**
✅ `land_area_m2`; `usable_area_m2` is `living_size`. ❌ Treat `size` as usable area (as the label "Diện tích sử dụng" (usable area) in the JSON suggests).
*Why:* verified with the data: `width × length / size` has median **1.00**; `living_size/size` has median ≈ 2 (multi-storey houses). The JSON label is misleading. Alonhadat only has land area, so land area is used to make the two sources **comparable**.

**D23 · Missing land area (182 Nhà Tốt listings) → drop the row**
✅ Drop. ❌ Fill from width × length; ❌ fill with the median. *Why:* area is the most important variable and is used to compute price per m²; filling from width×length creates a spurious relation. Only 0.8%.

**D24 · Area ∈ [10; 5000] m²**
✅ Drop outside the range (17 + 8 listings). *Why:* below 10 m² (one listing says 1 m²) is a typo; above 5000 m² is land/agricultural, not "housing" in the same model. A rough threshold; can be relaxed to keep villas on large plots.

**D25 · Strict dimension parsing: ambiguous strings → empty**
✅ `5m`, `4,5m`, `10,m` are read; `4m5m`, `3,5/6m`, `17mm` → empty. ❌ Guess ("4m5m" = 4.5).
*Why:* missing is better than **wrong**: a wrong value makes the model learn the wrong thing; losing ~6 cells is negligible.

**D26 · Cross-check width × length against land area; ratio outside [0.5; 1.8] → empty both**
✅ (40 Alonhadat listings, 295 Nhà Tốt listings). ❌ Range-check each dimension separately. *Why:* each value alone can look reasonable but the pair does not match the area → at least one of the three numbers is wrong; we do not know which, so the pair is treated as noise. Up to 1.8× is allowed because irregular (trapezoid) lots have width×length > area.

**D27 · Floors ∉ [1; 20] → empty; bedrooms > 20 → empty; 11-20 collapsed to 11**
✅. *Why:* 612 floors, 246 floors, 345 bedrooms are typos; Nhà Tốt encodes "more than 10 bedrooms" as 11, so Alonhadat 11-20 is collapsed to 11 for the **same convention**. *Note:* 11 is a **censored** value; when modelling it should not be read as exactly 11.

**D28 · Implausible values → set to empty (NaN), do NOT delete the row**
✅ Applied to floors, floor area, dimensions, road width. ❌ Delete the whole row. *Why:* the row still has a good price, area and location; only one field is noisy. Deleting the row loses useful information. *Contrast with D17-D24:* those are errors in the **target variable/land area** (which cannot be missing), hence the row is dropped there.

### E. Categorical variables

**D29 · Keep Vietnamese values, only merge synonyms; merge "biệt thự" (villa) + "liền kề" (terraced)**
✅ `Nhà mặt tiền` (A) = `Nhà mặt phố, mặt tiền` (N); `Nhà trong hẻm` = `Nhà ngõ, hẻm`; `Biệt thự, nhà liền kề` (A) = `Nhà biệt thự` + `Nhà phố liền kề` (N); `Hướng Đông Nam` = `Đông Nam`; `Đã có sổ` = `Sổ hồng/ Sổ đỏ`. ❌ Keep each source's wording literally; ❌ translate to English.
*Why:* keeping the literal wording turns the same meaning ("house in an alley") into two groups, every `groupby` and chart gets split in two, and the model learns two variables. Merging synonyms is **schema integration** (L3 slides). *Trade-off:* Nhà Tốt separates villas and terraced houses (1.7 thousand listings) while Alonhadat has only 1 group (10 listings) → we had to merge to match. *If you want to keep them separate* in Nhà Tốt, it is possible, but the Alonhadat group becomes a 5th group.

**D30 · Collect houses only: the Alonhadat crawler skips apartments, land, offices, hotels, boarding houses**
✅ Filter at crawl time by the site's `Loại BDS` field (`HOUSE_TYPES`), shared by both crawlers; the cleaning step stays as a safety check (0 rows removed). The 64 non-house listings of the first crawl were removed from the raw file. ❌ Crawl everything and drop later (what the first crawl did); ❌ keep as separate types; ❌ keep everything and filter in EDA.
*Why:* the target is **housing** prices, and every wasted request counts because Alonhadat rate-limits (HTTP 429 after about 26 detail pages at one request per 20 s). Evidence: these types have very high missingness in floors/bedrooms (land 65-100%, offices 22%, apartments 18% vs townhouses 5%); they do not share the same attribute set and pricing mechanism (land has no floors). Keeping them together adds noise to `num_floors` and to the price-area relation. *Evidence:* `qc/B1_alonhadat_raw_missing_by_type.csv`.

**D31 · Empty legal status stays empty (not 0); add ordinal `legal_level` 0-3**
✅ `legal_status` with Vietnamese labels, empty = `NaN`; `legal_level`: 3 = Sổ hồng/đỏ (full title certificate); 2 = Giấy tờ hợp lệ/Đang chờ sổ (valid papers/title pending); 1 = Sổ chung-vi bằng/Giấy viết tay (shared title or notarised record/handwritten papers); 0 = Không sổ (no title). ❌ Empty = 0 (you once asked); ❌ `LabelEncoder` (alphabetical order).
*Why:* empty means **not declared**, not **no title**. Check: among listings with empty legal status, 26% (Alonhadat) and 32% (Nhà Tốt) of descriptions still mention "sổ hồng/đỏ". Assigning 0 merges "unknown" with "no title" and pulls the "no title" signal the wrong way. `legal_level` is self-defined because `LabelEncoder` sorts alphabetically (see 2.3). Level 2 for "Giấy tờ hợp lệ" is a small guess (20 listings). *Evidence:* `qc/C2_legal_missing_vs_text.csv`.

**D32 · Checkboxes: `check` → 1, unticked → empty (not 0)**
✅ `has_*` (Alonhadat) and the 8 Nhà Tốt feature checkboxes. ❌ 0 for unticked boxes (our first version).
*Why:* 7-18% of **unticked** listings still mention a garage/kitchen/rooftop in the description (16-24% among ticked ones). So unticked ≠ absent. Nhà Tốt: 37% of listings mentioning "hẻm xe hơi" (car-accessible alley) have the box unticked. Assigning 0 would wrongly assert "absent". *Consequence:* these columns are 51-100% empty; tree models (for example `HistGradientBoosting`) can take NaN directly; linear models need a 0 fill *plus a missing-indicator column*. *Evidence:* `qc/C1_checkbox_vs_text.csv`.

**D33 · `pty_characteristics` (multi-label) → 8 separate binary columns**
✅ One column per characteristic (car-accessible alley, widening at the back, …). ❌ Keep the list `[2, 3]`; ❌ one-hot a single multi-valued column. *Why:* a listing can have several characteristics at once, so it is not a single categorical variable; each characteristic is its own flag.

### F. Address

**D34 · Use the NEW address (`_v3` / `dia_chi`)**
✅ `province`, `ward`, `street` by the new administrative units. ❌ Use the old address; ❌ use both.
*Why:* `_v3` = the address after the 2025 mergers (evidence: Bình Dương → Hồ Chí Minh City, Long An → Tây Ninh, 12.1% of listings change province). The new address is current, and **both sources have it** (Alonhadat `dia_chi`, Nhà Tốt `_v3`) so they are comparable; using both duplicates information. *Evidence:* notebook 02 section 2.1.

**D35 · Also keep `district_old` (old district)**
✅ Keep as an auxiliary column. ❌ Drop entirely (as in the original idea "take only the new address").
*Why:* new wards ≈ 600 values, too fine for many encodings; the old district (≈ 250) is an intermediate level for hierarchical grouping, and it is the level home buyers are familiar with. It is *kept with a clear "old" name* to avoid confusion. You decide whether to drop it in the EDA step if not needed.

**D36 · Unicode normalisation and tone-mark position**
✅ NFC; `Ð` (U+00D0) → `Đ` (U+0110); old-style to new-style tone placement (`Hoà` → `Hòa`, `Thuý` → `Thúy`), **but keep** `Hoàng`, `Huỳnh`, `Quý`. ❌ Strip diacritics entirely; ❌ no normalisation.
*Why:* otherwise "Biên Hoà" (Alonhadat) ≠ "Biên Hòa" (Nhà Tốt) and `Ðiện Biên Phủ` ≠ `Điện Biên Phủ` → the same place becomes two values and joins/groupbys break at merge. The rule applies only at the **end of a word** and leaves the position after `q` unchanged, so it does not break "Hoàng", "Huỳnh", "Quý" (tested). Stripping diacritics loses readability and makes different names collide.

**D37 · Street names: drop the prefix "Đường" (street), house numbers, alley prefixes (hẻm/ngõ); Title Case; all-digit strings → empty**
✅. ❌ Keep the user-typed string. *Why:* Nhà Tốt lets users type freely, so we get `tô ngọc vân`, `Xa lộ hà nội `, `146 an duong vuong`, `Hẻm 284 Đường Long Thuận`, and cells containing phone numbers. Without normalisation the same street becomes dozens of variants. *Limit:* cannot fix street names without diacritics or abbreviations; some noise remains (e.g. `Gh`).

**D38 · Reconcile the administrative-unit type (Phường/Xã, ward/commune) in the merge step**
✅ Split out `ward_type`, **look it up from Nhà Tốt** for Alonhadat (98.9% resolved; 34 listings changed). ❌ Keep each source's wording; ❌ drop the prefix.
*Why:* Alonhadat calls every unit "Phường" (for example *Phường Củ Chi*), Nhà Tốt distinguishes *Xã Củ Chi*; kept as is, the same place does not match. Dropping the prefix altogether loses the **urban ↔ rural** information, which matters a lot for land prices. Nhà Tốt is the reference because it has the official classification. *Limit:* 7% of Alonhadat (province, ward) combinations do not appear in Nhà Tốt; the original text is kept for those.

### G. Extraction from the description

**D39 · Rule-based (regex) instead of NLP/language models or geocoding**
✅ Regex + mining the phrase pattern "gần/sát/cạnh + X" (near/next to/beside + X). ❌ Vietnamese NLP models (PhoBERT…) or LLMs; ❌ geocoding addresses → real distances.
*Why:* (i) each flag is **explainable and checkable** (open samples to see whether it is right, for example `qc` + `prec.py`); (ii) no external service/key/cost, fully reproducible; (iii) the course project aims at understanding the process rather than SOTA NLP. *Trade-off:* only know "mentioned", no distance; small noise ("ngay trung tâm Nguyễn Đình Chiểu" is a street name). *Upgrade path:* geocoding (OSM/Google) → distance to the centre/POIs; worth doing if accuracy must increase, since location is the most important variable (section 2.2a).

**D40 · Fill gaps from the description only when the original column is empty, with cross-checks and provenance**
✅ Width×length (must ≈ area), bedrooms, WC, road width; column `filled_from_text`. ❌ Do not fill; ❌ fill with mean/median; ❌ overwrite the original value.
*Why:* the information really exists in the text (the seller writes "4x22m, 3PN", i.e. 4 by 22 m, 3 bedrooms) but the structured field is empty; extracting it beats statistical imputation (no "invention"). The constraint width×length ≈ area removes wrongly extracted pairs. Always **record provenance** so it can later be removed/compared. The L3 slides list the ways to handle missing values (drop the record, fill by hand, global constant, and statistical methods); we chose "take it from another information source of the same listing" because it is more reliable than the statistical methods. *Risk:* regex errors; `filled_from_text` lets us measure the impact.

**D41 · Keep 23/32 `txt_*` flags, selected by residual analysis**
✅ Regress log(price per m²) on province + house type + log(area) + source (R² = 0.448); add 32 flags → 0.561; **drop 9 flags with |t| < 4** (near hospital, near airport/bus station/train station, garage, new house, garden, sổ hồng, owner-direct, old house, planning) → 23 flags give R² = 0.560. ❌ Keep all 32; ❌ pick by intuition; ❌ keep only a few "sensible" flags.
*Why:* you asked "keep them if they are really useful for EDA/modelling" → we had to **measure**. Result: 9 flags add no signal (some very rare, such as pool/garden; some masked by other variables, such as "sổ hồng", since legal status already has its own column). Dropping them reduces noise and column count while R² barely moves. *Critique in 2.2b:* the selection used the whole dataset → very small leakage, so repeat it on train when modelling. *Interpretation note:* `txt_rooftop`, `txt_elevator` may be indicators of "a big multi-storey house" rather than causes of price. *Evidence:* notebook 03 section 7.3; `src/clean/text_features.py` (notes).

**D42 · Extract `rental_income_vnd_month`**
✅ One numeric column: the monthly rental income stated in the description (345 + 1905 listings). ❌ Only a "currently rented" flag. *Why:* an investor's price ≈ income × payback multiple; the concrete amount carries a stronger signal than a binary flag. Sparse (≈ 10%), missing = *not stated*, not 0. The unit `m` (metres) was removed from the regex because "5m" was being read as 5 million.

**D43 · Cut the description at the phrase "một số căn tương tự…" (some similar houses…)**
✅. *Why:* many listings paste a list of other houses (different prices, areas); extracting from that part would assign another house's attributes to this one.

**D44 · Mask phone numbers in title/description with `[PHONE]`**
✅ (20 + 603 listings). *Why:* personal data, no predictive value, safe when submitting/sharing the report.

### H. Duplicates and outliers

**D45 · Remove duplicates within each source: same price + area + ward + description**
✅ (17 Alonhadat listings, 67 Nhà Tốt listings). ❌ By listing id only (misses reposts); ❌ by price + area only (confuses houses in the same project).
*Why:* listing ids are already unique (checked in table A) but identical descriptions appear under several ids → reposts. The description is added to the key so that **different houses with the same price/area are not wrongly deleted** (terraced projects).

**D46 · Remove cross-source duplicates: same province + ward + street + price + area → keep Nhà Tốt**
✅ (101 Alonhadat listings). ❌ Keep both; ❌ match by description. *Why:* two copies of one house would be counted twice and fall on different train/test sides (leakage). The description is not used because the two sides write differently (median Jaccard 0.27). The 5-field key is strict; **precision measured** by width/length (95.5%/92.1% agreement) → ≈ 5% may be wrong, accepted. Nhà Tốt is kept because it has more structured attributes. *Evidence:* notebook 04 section E2.

**D47 · Attach `house_group_id` instead of deleting every listing "suspected to be the same house"**
✅ Group = province + ward + street + land area (21276 groups; 2892 groups with ≥ 2 listings = 7898 listings; largest 21 — data version 2). ❌ Delete; ❌ ignore.
*Why:* these listings may be the same house but may also be genuinely different houses; not certain enough to delete. But when **splitting train/test** the whole group must stay on one side (`GroupKFold`), otherwise the score is inflated. This is a point the feedback did not mention.

**D48 · Statistical outliers only flagged; per province, on log scale, 3 × IQR**
✅ `outlier_price_per_m2` (118 listings), `outlier_land_area` (71 listings). ❌ Delete everything outside the IQR; ❌ z-score; ❌ one nationwide threshold.
*Why:* (i) the distribution is right-skewed → only on **log** scale is it symmetric; z-score on raw prices is pulled by the tail; (ii) price per m² in Hồ Chí Minh City-Hà Nội differs completely from small provinces → computed **per province** (provinces with < 200 listings pooled as "Other"); (iii) k = 3 (extreme outliers) instead of 1.5 because the upper tail is real frontage houses; (iv) only **flag**, so EDA/modelling decides whether to keep or drop. *Note:* this flag is computed from the price → **must not be used as a feature** (section 4).

### I. Merging

**D49 · `concat` by column name (union); columns from one source only → empty in the other**
✅. ❌ Inner join/intersection of common columns (loses `usable_area`, `furnishing_status`); ❌ keep two separate tables. *Why:* matches the requirement "whatever exists in one file but not the other is left empty"; keeps maximum information; the two tables already share a schema so `concat` fits the nature of the data (two sets of listings, not two tables of different entities that need a join).

**D50 · `price_per_m2_vnd` recomputed, not Nhà Tốt's `price_million_per_m2`**
✅ Price / land area, rounded, same formula for both sources. ❌ Use the existing column. *Why:* the two sources must share one definition; Nhà Tốt's column is missing when area is missing and does not exist in Alonhadat.

**D51 · Dates: `posted_date` is a date (no time)**
✅ Alonhadat `dd/mm/yyyy`; Nhà Tốt epoch ms → Vietnam time (UTC+7) → date. *Why:* day is the only granularity the two sources share; adding 7 hours keeps listings posted near midnight from slipping to another day. *Important note (found in notebook 05, Q9b):* for Nhà Tốt, `list_time` is the **latest refresh**, not the first posting (`orig_list_time`, dropped in D14): 19.5% of listings were refreshed > 7 days after first posting. So Nhà Tốt's `posted_date` = "latest posting/refresh date". Over a ~2-month window the difference is small (median 1 day). *Could change:* also keep `first_posted_date` from `orig_list_time` if listing age needs analysing. *Limit:* short time span.

**D53 · Do NOT put the time factor (posting date) into the model for now**
✅ Drop `posted_date` from the features; handle time risk with time-based checks and periodic retraining. ❌ Add posting date / listing age as a feature.
*Why (measured, notebook 05 sections Q8-Q9b):* (i) no price drift within the window: Spearman(posting date, price residual) = 0.008; (ii) training on older listings and testing on the newest 20% (19-25/11/2026): median APE 16.5% vs 16.2% with a random group split, bias only +0.45%; **adding the posting-date variable does not help** (16.6%); (iii) tree models **do not extrapolate**: a date after the last training date is treated like the last date → the variable only "memorises" the 2-month snapshot; (iv) posting date is confounded with source (Alonhadat mostly November). *Trade-offs/limits:* the test window is only 7 days, data ~2 months → no conclusion about long-term trends or seasonality; with ≥ 12 months, consider a monthly price index (market information) instead of raw dates. *Time features forbidden when pricing a new listing:* listing age, "price reduced" flag, `original_price`/`price_diff` (post-listing information).

**D54 · Listings suspected to be the same house but with a different date/price: keep as separate rows + `house_group_id`, delete only exact duplicates**
✅ Delete only when price + area + ward + description match (or the 5-field cross-source match); listings with the same street + area but a different price/date are kept and grouped. ❌ Delete every listing in a group except the newest/oldest; ❌ treat different prices as one house changing its price.
*Why (notebook 05, Q9b):* among 1704 groups with different posting dates and consistent width/length (very likely the same house): identical price 27.6%, later listing dearer 33.3%, cheaper 39.1%; when prices differ, the median change is −0.7% but P10 −26%, P90 +44%. There is no "later listing is cheaper" rule, and the group key also mixes in *different* houses on the same street with the same area (terraced houses) → not certain enough to delete. *Trade-off:* near-duplicate rows remain; handled in the data split by `house_group_id`. *Acknowledged weakness:* when deleting exact duplicates we keep the first row **in crawl-file order**, not by date; since price and description are identical, only the kept row's `posted_date` is arbitrary; should change to keeping the newest copy (current price).

### K. External data, old/new addresses and time (details in `docs/external_data_and_time.md`)

**D55 · External data is not mixed into the main model's training table**
✅ Use external data to measure the time trend separately; the main model still trains on our own homogeneous crawled data. ❌ Pool everything into one table and add a year variable. *Why:* different sources, so the year variable is confounded with source and region (the measured source gap is ≥ ±10%); decision trees do not extrapolate in time; macro variables are constant within each window so they carry no information.

**D56 · Shared spatial key = new province | normalised old district; no ward across periods**
✅ Key new province + old district (98.7-100% matched). ❌ Convert everything to new addresses; ❌ convert everything to old addresses; ❌ province only. *Why:* our crawled data has new wards but old districts, the external data has only old addresses (even listings after 07/2025, measured); no official old→new ward table is used (in the Nhà Tốt data the old→new relation is many-to-one, D94); province alone is too coarse (region explains ≈ 70% of the variance).

**D57 · Map old province → new province with the 63→34 table**
✅ Table per Resolution 202/2025/QH15 in `src/external/address.py` (checked for exactly 34 provinces, 63 old provinces). ❌ Guess by name. *Why:* each old province belongs to exactly one new province, so the mapping is exact.

**D58 · Merge Quận 2, Quận 9, Thủ Đức into one "Thủ Đức" key**
✅ In Hồ Chí Minh City, keys 2, 9, thủ đức → thu duc. ❌ Keep the three old districts. *Why:* merged on 01/01/2021; Nhà Tốt writes "Thành phố Thủ Đức", the old source writes three districts; without merging, ≈ 1700 rows do not match.

**D59 · Drop reposts, keep the first posting**
✅ Drop duplicates on (province, district, ward, street, price, area, floors, bedrooms) in tinixai (−25%), likewise for s1 and crawl_data. ❌ Keep all; ❌ keep the newest. *Why:* reposts count slow-selling houses many times; the index follows the first asking price. Measured impact: Hà Nội +13.4% → +14.1%, Hồ Chí Minh City +6.3% → +4.9%.

**D60 · Price index = hedonic monthly dummies, per city**
✅ log(price per m²) on district effects + log area (quadratic) + alley + frontage + villa + month. ❌ Raw median price per m²; ❌ repeat-sales. *Why:* the raw median mixes in composition (Hồ Chí Minh City raw −0.8% while the controlled index is +4.9%); the same house cannot be tracked over time. *Limit:* approximate confidence intervals, narrower than reality.

**D61 · Time used as a drift adjustment; no chaining of indices across windows from different sources**
✅ Subtract the trend (fitted on the training months) from the target, then add it back. ❌ Add "month" as a raw feature; ❌ chain the indices of two sources. *Why (measured, tinixai):* a model without time is biased −7.1% in Hà Nội when prices rise; the adjustment brings it to +0.7%; median error only 18.45% → 18.30%. The jump between sources is confounded with the source gap.

**D62 · Exclude `house_data_hcm.csv` and `House_data.xlsx`**
✅ Not used. ❌ Use as extra training data. *Why:* `Land_Value = Area × Land_Price/1000` holds 99.9% (derived column), `Frontage` repeats values, apartments mixed in, suspected synthetic; the xlsx file has no dates and covers only Hồ Chí Minh City.

**D63 · s1: keep only rows with an unambiguous price and area**
✅ Accept when the entity list has exactly one valid price and one valid area (40% of rows remain). ❌ Fill by guessing; ❌ take the first value. *Why:* s1 has only text/entities; losing rows is better than guessing, because price errors feed straight into the index.

### L. Formal modelling (29/11/2026; code `src/model/`, figures `data/processed/qc/model_*.csv`, plan `docs/experiment_plan.md`)

All numbers below are **median APE on the dev set** (85% of house groups), `GroupKFold(5)` by `house_group_id`, averaged over 3 seeds, unless stated otherwise. The hold-out test set is scored only in D77.

**D64 · Hold out 15% of house groups as a test set, scored exactly once**
✅ `GroupShuffleSplit(test_size=0.15, random_state=2025)` → 3466 test listings, 19673 dev listings; province/house type/source composition differs by ≤ 0.8 percentage points between the two. ❌ Use all 23139 listings for CV as in the exploratory phase. *Why:* every choice (model, parameters, features, segment thresholds, interval calibration) is learned on dev; the final reported number needs a set never looked at. *Evidence:* `model_split.csv`, `model_split_balance.csv`.

**D65 · Tune with random search nested inside GroupKFold (12 configurations × 3 inner folds × 5 outer folds)**
✅ Select parameters within the fold; report both "nested" (per-fold parameters) and "global best" (one set for all 3 seeds). ❌ Grid search on the whole dev set and report that same number. *Why:* nested ≈ global best (XGBoost 15.73% vs 15.70%) → parameter selection does not make the result optimistic. Tuning gains 0.4-0.6 points over the hand-set parameters of the exploratory phase (XGBoost 16.32 → 15.70; HGB 16.38 → 15.97; CatBoost 16.57 → 15.92). *Evidence:* `model_compare_results.csv`, `model_compare_inner_scores.csv`.

**D66 · Compare 5 GBMs + Ridge + baseline; XGBoost is the main tuned model, CatBoost + TE is on par**
Results: XGBoost 15.70% · CatBoost + TE 15.71% · CatBoost (native categoricals) 15.92% · HistGradientBoosting 15.97% · LightGBM 16.21% · Ridge 19.48% · baseline district median price per m² × area 26.87%. The four GBMs differ by < 0.6 points → **the library matters less than the features**; all four kept for the ensemble (D74). Sanity checks on XGBoost: shuffled labels R² = −0.08; random per-listing split 15.47% vs group split 15.68% (0.2 points apart; a small gap does not by itself show that re-posts cannot leak, so version 2 checks the split directly: `split_group` D96, near-copies and external overlap D105-D106).

**D67 · Keep the 23 `txt_*` flags fixed; do not reselect within folds**
✅ Use all 23 flags. ❌ Reselect by |t| ≥ 4 within the train fold (A3). *Why:* selecting within the fold is **0.15 points worse** (15.85% vs 15.70%) because it drops weak-signal flags that trees still use; the leakage from selecting flags on the whole dataset (the concern in D41) measures ≤ 0.15 points → noted, accepted.

**D68 · Location encoding keeps 3 levels province → old district → ward; no ward × house type, no street encoding**
C1a adding ward × house type 15.75%; C1c adding district × house type 15.73% (≈ 15.70%); C1b dropping ward 16.50% (clearly worse). Street encoding (smoothing m = 10 or 30, within ward or within district) only +0.01-0.02 points → not worth 1-2 extra columns.

**D69 · No sample weights to fix the two price extremes**
✅ Report the bias at the extremes as a limitation. ❌ Weights `1 + α·|log price − median|`. *Why (B1):* α = 0.5 / 1 / 2 worsens medAPE by 0.2 / 0.5 / 0.6 points while the D1 bias only drops 19.2 → 16.6%, D10 from −15.7 → −14.5%. Shrinkage to the mean at the extremes comes from label noise (very cheap/very expensive houses are few and asking prices are arbitrary), not from the model lacking incentive. *Evidence:* `model_weights_sweep.csv`.

**D70 · Quantile loss 0.5 does not replace squared loss; 80% prediction interval = q10/q90 + conformal calibration (CQR)**
q = 0.5 gives 15.8% vs 15.7% (no better). Raw q10/q90 intervals cover only **68.7%**; CQR (score `max(lo − y, y − hi)` on OOF within the train fold, 0.8 quantile) lifts it to **80.7%** but the intervals are wide (median relative width ≈ 100% of price) and by decile still fall short at D1 (61%) and D10 (60%) → on the test set also use CQR **binned by predicted price** (5 bins). *Evidence:* `model_intervals.csv`, `model_intervals_coverage.csv`.

**D71 · Price segments: fixed thresholds at 3 billion and 10 billion, derived from the predicted price; no separate classifier**
✅ Thresholds 3 / 10 billion (low 20% · mid 59% · high 22%). ❌ Tertiles as in the progress report. *Why:* (i) tertiles depend on sample composition (72% Hồ Chí Minh City): applied to Hà Nội, 67% of listings are "high", in Tây Ninh 85% are "low"; (ii) log price has a single peak, a 3-component GMM gives centres 2.1 / 5.9 / 15.2 billion (weights 20/58/22) → natural boundaries near 3 and 10 billion; (iii) round numbers mean something to buyers. Result (A2): derived from the predicted price, **accuracy 85.5%, macro-F1 0.84**, low↔high confusion 0.1%; a direct HGB classifier 85.7% (≈) → no second model needed. Tertiles (computed within fold) 81.0%. Relative segments by district (price per m² vs district tertiles) 63.7%: harder, reported for reference only. *Evidence:* `model_segments.csv`, `model_segments_confusion.csv`.

**D72 · Bring the description in via TF-IDF + Ridge predicting the residual (OOF within fold) + 20-dimensional SVD, with prices masked**
✅ `src/model/text_model.py`: mask every money phrase (`5,2 tỷ`, `950 triệu`, `9tr5`, `3.500.000.000 đ`, "giá: …") with `[MONEY]`, TF-IDF 1-2-grams (min_df 5, 30000 terms) fitted on the train fold, Ridge predicts `log(price per m²) − ward TE`, the OOF prediction becomes 1 feature `txt_ridge` + 20 SVD components. ❌ Feed raw TF-IDF to the trees (too sparse) or leave prices unmasked. *Result:* **15.70 → 15.22%** (+0.47 points), the single most effective step of phase 4. *Leakage check:* the 25 highest-weighted terms are "nhà mặt", "tầng", "lầu", "sân thượng", "hầm", "thang máy", "khách sạn", "vinhomes", "góc" (+) and "nhà vườn", "đất", "trọ", "nhà cấp", "vi bằng", "sổ chung", "xã" (−): all physical/legal descriptions, no money tokens. *Evidence:* `model_improve_results.csv`, `model_improve_text_terms.json`.

**D73 · Do not switch the target to log(price per m²)**
Predicting log(price per m²) and adding log area gives 15.73% vs 15.70%: no difference. Keep log(price) for easier explanation.

**D74 · Final model = mean log-price of 4 GBMs (XGBoost retuned on the text-augmented features, CatBoost + TE, HGB, native CatBoost) × 3 seeds**
On dev: single XGBoost after retuning 15.02% → mean of 2 models 14.83% → 4 models **14.76%** (per seed) and **14.48%** when averaging all 12 fits; adding LightGBM as a 5th does not help (14.81%). Compared with 16.25% in the exploratory phase and 26.9% for the baseline. *Why an ensemble:* the GBMs err on different listings; averaging reduces variance without adding assumptions. *Trade-off:* 12 models instead of 1, prediction time still < 1 second per listing. *Evidence:* `model_improve_final.json`, `model_improve_results.csv`.

**D75 · No separate model for Hồ Chí Minh City; no stronger TE smoothing for data-poor regions**
A Hồ Chí Minh City-only model 14.36% = the global model scored on Hồ Chí Minh City 14.36%. Smoothing m = 30 / 100 is worse in every region (Hà Nội 19.3 → 19.6 / 19.9%). Conclusion: Hà Nội and small provinces err more because of **lack of data**, not lack of model.

**D76 · Drift adjustment is an optional post-processing step, not a feature**
`src/model/drift.py::adjust_for_month` adds `k months × city slope` (Hà Nội 0.0157, Hồ Chí Minh City 0.0042 log/month from the tinixai index) to the log prediction; for example a 5.85 billion house used in 03/2027: Hà Nội +6.5%, Hồ Chí Minh City +1.7%. It is extrapolation, stated clearly when used (D61).

**D77 · Final reported numbers come from the hold-out test set (3466 listings, scored once, 5 seeds)**
Ensemble D74 on test: **median APE 14.08%**, within ±20% **65.1%**, within ±10% 38.1%, R² (log) **0.898**, median bias +0.4%. Single models (mean of 5 seeds): XGBoost 14.03%, CatBoost 14.02%, CatBoost + TE 14.06%, HGB 14.67% → on test, the ensemble does not beat the best single model on medAPE (0.05 points apart, within noise) but is better on within ±20% (65.1 vs 64.4-64.7%), R² (0.898 vs 0.894-0.895) and log RMSE; the ensemble is kept because it is more stable across seeds and sets. Bias by decile on test is smaller than on dev: D1 +11%, D10 −11% (dev +19 / −16%). 3/10 billion segments: accuracy **87.9%**, macro-F1 0.863, no low↔high confusion beyond 1 listing. 80% intervals: raw 70.2% → CQR **81.7%** (median relative width 86%), binned CQR 81.6%, by decile D1 74% and D10 71% still short. *Reading:* test is about 0.4-0.6 points better than dev, possibly because of fitting on more data (the whole dev set) and averaging 5 seeds; the gap to the district × area baseline (26.9%) and to the exploratory phase (16.25%) is clear. *Evidence:* `model_holdout_results.csv`, `model_holdout_breakdown.csv`, `model_holdout_segments.csv`, `model_holdout_interval_by_decile.csv`, `model_holdout_predictions.csv` (data version 1; now in `qc/v1/`).

### J. Verification

**D52 · A separate notebook 04 for "EDA in service of cleaning"**
✅ Gather the evidence tables/charts (A0, A, B, C, D, E) into one notebook. ❌ Scatter them across the cleaning notebooks; ❌ write conclusions without numbers. *Why:* readers can re-check every decision; follows the loop in the methodology diagram; tables saved as CSV to quote in the report.

---

### L2. Round 2: new information sources (29/11/2026; code `src/model/tables/{external_prices,external_model,geocode,osm_streets,external_coords}.py`, `src/model/{extra,run_round2}.py`; plan in section 11 of `docs/experiment_plan.md`)

All numbers below are **median APE on dev**, same `GroupKFold(5)` by `house_group_id` × 3 seeds as in section L; the measured model is the XGBoost tuned in D74 on the phase-4 final feature set (reference **14.87%**, reproduced exactly by the round-2 code). The test set is rescored only once in D85.

**D78 · Round 2 only adds information sources, does not change the evaluation; relaxes section 10 of the plan (external data, coordinates) but only on the input side**
✅ External data and coordinates as *features* for both dev and test; the 3466-listing test set stays unchanged so it can be compared with 14.1%. ❌ Mix external data into test; ❌ change the split.
*Why:* the noise floor of asking prices measured directly from the 2409 houses listed ≥ 2 times: predicting each listing by the median of the *other listings of the same house* gives medAPE **5.9%** (including the 22.6% same-price copies) and **11.1%** without copies, within ±20% 65.3%, equal to the model (65.1%). The group key is street + area, so 11.1% is an upper bound on the noise. The model at 14.1% is already near the floor; the remaining headroom lies in **information the model has not seen**, not in algorithms (every round-1 algorithm experiment was < 0.5 points). *Evidence:* computed in the 29/11 session on `housing_merged.csv`; price per m² within the same street + house type still varies 1.28× (P75/P25), predicting by the street median errs 14.4%.

**D79 · External data (tinixai, 1.22 million house listings 06/2025-03/2026) enters the model as a street-level lookup table and a transfer model, not as rows pooled into train**
✅ `tables/external_prices.py`: key new province | old district | street name (normalised as in D37); median, quartiles, listing count of log(price per m²) shifted to 03/2026 by the D76 slope, per street and per district, plus by frontage/alley position from the title, median area/floors/frontage/road width of the street; `tables/external_model.py`: LightGBM trained on 1.22 million external listings (area, floors, rooms, frontage, road, street/district encodings learned on the external data itself) then predicting our listings → `ext_model_z`. ❌ Pool 1.2 million rows into train: 8-17 months offset (Hà Nội +1.5%/month), no descriptions, no text flags, no new wards, no platform source, and 53 times our own data so it would dominate (unlike Alonhadat: same window, same schema after reconciliation, only 8%). ❌ Match by ward: tinixai uses old wards, we use new wards, no conversion table (D55).
*Measurements:* coverage 99.6% of listings at district level, 74% at street level (median 413 external listings per street, vs < 3 of ours); correlation with our log(price per m²): district median 0.819, street 0.831, smoothed street 0.840, **transfer model 0.900** (on its own it predicts our listings with 18.7% error without having seen any of them). In the model: 5 compact columns **+0.43**, full columns **+0.59**, full columns + transfer model **+0.83** (14.87 → 14.04%). *No leakage:* the table and the model read only external listings' prices. *Note:* the external dataset's licence has not been checked; used for study only (noted in the README).

**D80 · Coordinates = street centroid, three sources in priority order, fallback to the ward centroid; no house-number geocoding**
✅ (1) Public Nominatim/OSM for 655 new wards (649 with coordinates) and the ward-street combinations with the most listings (≈ 300, 95% street-level hits); (2) offline OSM Vietnam (Geofabrik .pbf, 249 thousand named road segments): match the normalised street name within 4 km of the ward centroid (12 km = low confidence) → 5354 / 7097 combinations; (3) street centroids from the 17 thousand Hồ Chí Minh City listings with lat/lng in the `QuangHoDev` dataset; the rest get the ward centroid. Result: 99.9% of listings have coordinates, 84% at street level, 13% ward centroid. Features: lat, lon, two axes rotated 45°, distance to the city centre, coordinate confidence level, median log(price per m²) of the 10 and 30 nearest **train** listings (OOF within train, D47) and of the 10/30 nearest **external** listings (12.7 thousand Hồ Chí Minh City listings 11-12/2025, only when within 3 km). ❌ Nominatim for all 7097 combinations: ~5 s per query at the 1 request/second limit → 10+ hours; ❌ house numbers: not in the data and private information.
*Why worth trying:* ward encoding is a step function (two houses 200 m apart in different wards = two different worlds); street encoding (D68) failed because 4394 streets are too sparse; coordinates let streets with few listings borrow their neighbours' prices. *Measurements:* coordinates + distance **+0.55**; + k nearest neighbours **+0.60**; + external neighbours **+0.63** (14.87 → 14.24%). OSM lacks 1418 of our street names (abbreviations, alleys with their own names).

**D81 · Pre-trained embeddings (PhoBERT-base-v2, multilingual-e5-base) cannot replace TF-IDF → dropped**
Ridge OOF on the location residual + 16 PCA components: PhoBERT **−0.03**, PhoBERT without PCA −0.01, e5 −0.03 points against the reference that already has TF-IDF. Price-masked TF-IDF has already taken all the description signal; embeddings are also heavier for the demo (540 MB, need a GPU for batch computation). Computed on the rack GPU (torch 2.4.1 + cu121 because of driver 535; transformers 4.46).

**D82 · Anti-repost weights (1/n, 1/√n by the house's listing count in train) → dropped**
−0.17 and −0.08 points. GroupKFold already blocks the leakage (D47); the weights only reduce the effective amount of data. Reposts with different prices continue to be kept as separate rows (D54).

**D83 · Combine external prices + coordinates, then retune: 13.87% → 13.76%**
Combining D79 + D80: **13.87%** (+1.00 over the reference). Ablation: without external prices 14.23% (external prices still worth 0.36 once coordinates are present), without coordinates 14.03% (coordinates still worth 0.16 once external prices are present) → the two sources overlap partly, keep both. Random search over 12 `xgb_wide` configurations (inner GroupKFold(3)): best 2500 trees, lr 0.02, depth 10, colsample 0.5, min_child 10, λ 3 → on the outer folds **13.76%** vs 13.87% with the old parameters → kept. No grid search: 8 hyperparameters × 3-5 levels is tens of thousands of configurations; random search with the same budget covers better (Bergstra & Bengio 2012); the wide 30-configuration grid in D74 beat the 12-configuration grid by only 0.15 points.

**D84 · Round-2 ensemble = mean log price of XGBoost + CatBoost + TE + native CatBoost (3 models), no stacking**
Each model on the combined feature set: XGBoost 13.76%, native CatBoost 13.92%, CatBoost + TE 14.05%, HGB 14.25%, LightGBM 14.29% (each model improves ≈ 1 point over D74, consistently). Added in rank order: top-3 **13.59%** (per seed) is best; adding HGB gives 13.52% on seed 0 but the 3-seed mean is no better, adding LightGBM worsens it → both dropped. 3-seed average: **13.28%**. NNLS stacking (weights xgb 0.43 / cat 0.26 / cat_te 0.25, scored on a different seed) 13.56%, not ≥ 0.1 better → keep the simple mean. Versus round 1: 14.68% → 13.59% (**−1.09 points** on dev). *Evidence:* `model_round2_results.csv`, `model_round2_final.json`, `model_run_round2.log`.

**D85 · Second test scoring (same 3466 listings, 5 seeds): the round-2 ensemble reaches median APE 12.54%**
Stated clearly: this is the **second scoring** on the same test set (the first, D77, = 14.08%); the configuration was fully fixed on dev (D78-D84) before scoring and the test set took part in no choice, but in principle every extra scoring makes the test number slightly more optimistic, so both are reported. Results: medAPE **12.54%** (−1.54 points vs the first scoring; dev predicted −1.09), within ±20% **68.0%** (65.1%), within ±10% 40.5% (38.1%), R² **0.912** (0.898), median bias −0.4%. Single models 12.86-12.97%, the ensemble beats the best single model by 0.3 points (in round 1 only within noise). By region: Hồ Chí Minh City 11.9% (round 1 ≈ 12%), Đà Nẵng 12.6%, **Hà Nội 16.6%** and other provinces 17.5% (round 1: 19-24%) → external data helps most where we have few listings, exactly the mechanism expected in D79. Price extremes: D1 +12%, D10 −10% (round 1 +11 / −11%), **unchanged**: new information sources do not cure the shrinkage to the mean. 3/10 billion segments: accuracy **88.7%**, macro-F1 0.873 (87.9% / 0.863), still no low↔high confusion. 80% intervals: raw 60.5% → CQR **82.3%** (median relative width 81%), binned CQR 82.2%; D1 74%, D10 73% still short. The raw quantile models cover worse than in round 1 (70%) because the new parameters are deeper, but after calibration they are equal. *Evidence:* `model_holdout_results_r3.csv`, `model_holdout_breakdown_r3.csv`, `model_holdout_segments_r3.csv`, `model_holdout_interval_by_decile_r3.csv`, `model_holdout_predictions_r3.csv`; `data/processed/model_final_r3.joblib` (on the run machine, not in Git).

### M. Data version 2 (December 2026): coordinates, more data, who posted the listing (D86-D94; code `src/collect/`, `src/clean/add_extra_fields.py`, `src/external/geocode_alonhadat.py`, `src/model_check/extra_fields_check.py`)

**D86 · Collect the property's coordinates and a few non-personal codes from the Nhà Tốt API (revises D01)**
✅ Keep `latitude`, `longitude`, `location` (the same point with more decimals), `location_id` (OpenStreetMap object), Chợ Tốt's own codes `region_v2` / `area_v2` / `ward`, `unique_street_id`, `pty_project_name`, `contain_videos`, `company_ad`. ❌ `number_of_images` (the crawler's image filter removes every key containing "image", so it is always empty; the column was removed); ❌ seller, account, contact and advertising fields.
*Why:* location is the number-one price factor (≈ 70% of the variance) and the API returns the coordinates **of the house**, not of the seller. The first crawl left them out (D01, following the limits of the supplied example); the team decided to collect them in December 2026. The endpoint, the rate limit (≥ 3 s between calls, ≤ 50 listings per call) and the no-seller-data rule are unchanged. *Caveat:* a decision of the team; state it in the report.

**D87 · Replace the Nhà Tốt raw data with a fresh crawl instead of recovering coordinates for the old listings**
✅ Crawl again and keep every old listing that is still online (it is inside the fresh crawl with all its fields). ❌ Fill missing coordinates from neighbouring listings; ❌ keep the old listings without coordinates; ❌ geocode them one by one.
*Why (measured):* only **8007 of the 21673** old listings (37%) were still online two weeks later, so coordinates cannot be recovered for the other 13666 (sold or withdrawn). Fresh listings have coordinates in 99.99% of cases. *Trade-off:* the 13666 old listings are gone from the data and every number of version 1 changes; a copy of the old file is kept outside the project.

**D88 · Slice the Nhà Tốt crawl by district to pass the API cap**
✅ `crawl_nhatot.py --area-v2 CODE …` for the 257 districts present in the data (largest first), then `append_new_nhatot.py` appends only listings whose `list_id` is not yet in `nhatot_raw.csv` (one raw file; existing rows are never modified). ❌ Rely on the national and per-province queries: one query only serves its first 20000 results and the reported total of Hồ Chí Minh City is capped at 10000; ❌ wait for new listings.
*Why (measured):* the biggest Hồ Chí Minh City district has 2095 listings and the province-level crawl had 1824 of them (13% missing). Slicing added 4768 listings → 24705 raw listings.

**D89 · Alonhadat crawler: in visible Chrome it waits for a human on a limit or CAPTCHA page, it never bypasses a limit**
✅ When the site shows an access limit or a verification page, the visible-Chrome crawler only **waits** (no reload, no extra request) for up to `--verification-wait` seconds, then gives up; `--headless` stops at once. House types are filtered at crawl time (D30). ❌ Change the browser identity, retry in a loop or rotate addresses.
*Why:* the site answered HTTP 429 after about 26 detail pages at one request per 20 seconds. The limit is on the server side and hits both crawlers (D93); respecting it avoids harming the site and a longer ban. 100 listings were added after waiting. *Not checked:* `robots.txt` and the terms of use of Alonhadat; mention it in the report.

**D90 · Alonhadat coordinates by OpenStreetMap geocoding, kept only when verified with Nhà Tốt coordinates**
✅ Nominatim query "street, district, province" (fallback "street, district"), 1 request per second, one query per unique street (1260 queries, 83.6% matched in the first 1212). A point is kept as `street_verified` if it is ≤ 2 km from the Nhà Tốt median of the same street + district (≥ 3 Nhà Tốt listings), as `district_plausible` if there is no Nhà Tốt point on that street and it is ≤ 10 km from the district median (≥ 10 listings); otherwise blank. ❌ Leave all Alonhadat coordinates blank; ❌ query with the ward (the data has the new ward names, OpenStreetMap still has the old ones: 1 of 12 matched); ❌ keep unverified points (several hits were the wrong object: a stone workshop, a bus stop).
*Why:* Nhà Tốt coordinates come from OpenStreetMap too (`location_id = osm:…`), so geocoding with the same map gives a point of the same nature (street level) and both sources share the columns. *Evidence:* `qc/geo_alonhadat_check.csv`, `qc/geo_coverage.csv`: 972 listings can be compared with a Nhà Tốt street, median distance 0.78 km, 90th percentile 4.7 km, 74.6% within 2 km. Result: 1376 of 2041 Alonhadat listings have a point (667 `street_verified`, 709 `district_plausible`), 665 stay blank. *Limits:* 2 km and 10 km are our choice; the check cannot find errors on streets without Nhà Tốt listings.

**D91 · Who posted the listing: restore `chinh_chu`, add `company_ad`, one harmonised column (revises D11)**
✅ `is_company_ad` (Nhà Tốt: 1 = the API flags a business account, 0 = no flag, blank = listing not found), `is_owner_listing` (Alonhadat: 1 = the 'chính chủ' mark, else blank), `poster_is_business` (1 = Nhà Tốt business listing; 0 = Nhà Tốt not flagged or Alonhadat 'chính chủ'; blank = unknown). ❌ Alonhadat unticked = 0: an unmarked listing is not proof of a broker (37.6% of unmarked listings call themselves owner-posted in the text, against 78.6% of the marked ones); ❌ drop both.
*Evidence (EDA, ward fixed effects, 24240 Nhà Tốt listings):* 82% of the listings carry the business flag; within the same ward they are **6.0% cheaper per m²** (CI −7.5% to −4.5%), but **20% dearer** without fixing the ward, because business listings sit in expensive wards. For Alonhadat only 11 of 2041 listings carry the mark (+45%, CI −18% to +156%): no conclusion. *Caveat:* "0" for Nhà Tốt is inferred from a sample of 100 listings (78 flagged, 22 without the key, never `false`). Whether the model uses these columns is left to the modelling stage.

**D92 · Raw coordinates are an extra column, not a replacement of the district key (EDA)**
✅ Keep `latitude`/`longitude` in the table; do not treat them as a substitute for the old district. *Evidence (out-of-sample R² of log(price/m²), 24236 listings, `qc/extra_fields_location_r2.csv`):* province 0.389 → + old district 0.680 → + ward 0.705; province + cubic polynomial of (lat, lon) 0.433; old district + polynomial 0.681. A smooth function of the coordinates does not beat the old district; other uses (prices of neighbouring listings, distances to landmarks) are left to the modelling stage. The other new fields: project name +14.7% (CI +10.1% to +19.4%, 2.6% of the listings); `contain_videos` (code 1 or 2, meaning not documented) +0.4% (CI −1.0% to +1.9%): no effect.

**D93 · Two Alonhadat crawlers, one parser**
✅ `crawl_alonhadat.py` (Selenium + Chrome) and `crawl_alonhadat_requests.py` (requests + BeautifulSoup) share `parse_detail`, `parse_listing` and `COLUMNS`, so both give the same 22 columns and the same house-type filter; both append to the same CSV and skip listings by `ma_tin`. ❌ Only one. *Why:* `requests` is light, fast and can run unattended, but cannot answer a CAPTCHA; Selenium uses a real browser with a persistent profile and lets a person solve the CAPTCHA, but needs Chrome and someone at the keyboard. Both stop at HTTP 403/429/503 because the limit is on the server side (observed). The team also had two people crawling and the course invites trying several approaches. Nhà Tốt is the third approach: a public JSON API, which needs no HTML parsing.

**D94 · In the Nhà Tốt data the old → new ward relation is many-to-one (corrects the reason given in D56)**
Nhà Tốt returns the old (`ward_name`) and the new (`ward_name_v3`) ward of every listing: all **1383 old wards** map to exactly one new ward; of 645 new wards, 273 (42%) come from one old ward, the median is 2 and the maximum 9. So "many-to-many" in D56 and in `external_data_and_time.md` was an overstatement for the observed wards. D56 stays (wards are not used across periods) because no official table is used, the table covers only wards that have listings in 27 provinces, and the assignment is the site's own; building it from the data and applying it to the external sources is possible and not done.

### N. Round 3: the whole modelling redone on data version 2 (07-08/12/2026; branch `model-round3`; code `src/clean/house_groups.py`, `src/model/{run_round2,run_diagnostics,run_recheck,run_holdout,predictor}.py`, `src/model_check/{coords_audit,coords_signal,leak_twins,ext_overlap,noise_floor}.py`)

All numbers in this section are on **data version 2** (26282 listings). Dev numbers are median APE over `GroupKFold(5)` by `split_group` × 3 seeds (15 folds); a step is kept only if it gains ≥ 0.1 point. The version-1 numbers of sections L and L2 (D64-D85) stay as history and are **not compared** with these: the data, the split and the test set are different (version-1 files: `qc/v1/` and commit `845c8af`).

**D95 · Every model result is measured again on data version 2; the methods of rounds 1-2 are re-used, their numbers are not**
✅ New dev / test split (15% of house groups, seed 2025): dev 22327, test 3955 listings; the same steps as in rounds 1-2 (model comparison, feature steps, post-processing, new information sources, combination, tuning, ensemble, diagnostics, one test scoring). ❌ Keep the version-1 test set (3466 listings): 13666 of its Nhà Tốt listings no longer exist in version 2 (D87). *Status of the test set:* the version-2 test set was scored **once** (D105); the version-1 test set had been scored twice (D77, D85), on other data.

**D96 · One house = one `split_group`, built in the last cleaning step, used for every split (revises D47/D54 in practice)**
✅ `src/clean/house_groups.py`: union-find over `house_group_id` (notebook 03) and three links: (1) same province + old district + street + price, land area within 5% and the same floors; (2) the same description (≥ 80 characters after normalisation); (3) the same coordinate point (5 decimals) + price + rounded area. 21276 → **20343** groups (largest 53 listings); joins: 5006 by `house_group_id`, 567 by rule 1, 38 by rule 2, 328 by rule 3 (`qc/house_groups_links.csv`). ❌ Keep the grouping inside the modelling code (it describes the data, not a model); ❌ looser rules (area within 10%).
*Why:* a check of the first version-2 split found about 5% of the test listings with a near-copy of the same house in dev under another `house_group_id` (area 60 vs 61.5 m², old vs new ward name). *Manual check:* 42 random links between different `house_group_id` (14 per rule): rules 2 and 3 are almost always the same house re-posted; rule 1 joins a few different houses on the same street at the same round price, which only makes the split stricter. Moving the step from the model code to cleaning gave exactly the same partition, folds and labels. *Not claimed:* that all re-posts are found (see D105, near-copies).

**D97 · Model comparison on version 2: boosting family, CatBoost with target encoding as the main model**
Nested search, round-1 features: CatBoost + TE 15.74%, CatBoost 15.75%, HGB 15.88%, XGBoost 15.94%, LightGBM 16.11%, random forest 16.16%, OLS / Ridge / LASSO 19.2-19.3%, decision tree 20.4%; shuffled labels 45.8%. Boosting beats the linear models by 3.5-4.5 points (interactions of location, area and type); the boosting libraries are within 0.4 point. CatBoost + TE is the model tuned from here on (XGBoost was the main model on version 1).

**D98 · Feature steps on version 2: street-level encoding is now kept (revises D68 on version 2), text kept, target unchanged**
Street and street-within-district target encoding (smoothing m = 30) **+0.20**, TF-IDF + Ridge + SVD **+0.68**, log(price per m²) as target +0.02 (not kept, D73 stands). All kept steps together 15.00%, re-tuned 14.93% (`qc/model_improve_results.csv`); stage-4 ensemble of 4 GBMs 14.56% (per seed). The street level passes the threshold on version 2 although it did not on version 1 (D68); the cause was not investigated. *Reference for D99-D102:* the stage-4 features with CatBoost + TE, **14.97%**.
*Post-processing re-measured on these features:* tail weights hurt (α 0 / 0.5 / 1 / 2: 15.75 / 15.91 / 16.15 / 16.34%), CQR brings the 80% interval from 71-72% to 80.9% coverage, segments from the predicted price 85.8% vs a separate classifier 86.0%, a Hồ Chí Minh City-only model 14.43% vs 14.52% for the global model on the same rows → same decisions as D69-D71, D75.

**D99 · Coordinates: three options compared, the coordinates built from the address (round-2 method) are kept**
*Observation (data quality, `qc/geo_audit_tiers.csv`):* version 2 has the source's own coordinates for 97.5% of the listings and fewer than 1% are in the wrong province, but they are often not the house: of the Nhà Tốt points without an OpenStreetMap object (46% of all listings) 78% are shared by ≥ 5 listings and 69% serve ≥ 2 different streets, i.e. area centroids. *Signal (`qc/geo_signal_residual.csv`):* the residuals of a model without coordinates correlate 0.09-0.12 with the residuals of the 10 nearest listings, 2-3× a random same-ward or same-street control, mostly outside Hồ Chí Minh City. *Experiment (on top of the external prices, same parameters for all, `qc/model_diag_geo_paired.csv`):* no coordinates **14.10%**; the source's coordinates **14.00%** (−0.09 point, paired t p = 0.06, better in 10/15 folds); coordinates built from the address **13.88-13.89%** (−0.21, p = 0.002, 13/15 folds). Variants noted only: the source's points with weak ones removed 13.95%, with gaps filled from the built coordinates 13.89%, both sets 13.84%. ✅ Keep the built coordinates: the simplest option within 0.1 point of the best (rule in `run_round2.py`, `SIMPLICITY`), and the only single source with a clear gain over no coordinates. ❌ Both sets (+0.04 over the built ones, below the threshold, twice the columns). *Order of events, as it happened:* the source's coordinates were not collected in version 1, so the coordinates were built from the address in round 2 (D80); version 2 then retained the source's coordinates (D86) and they were audited and compared in round 3.

**D100 · External price priors re-measured on version 2: +0.87 point; licence recorded**
Same tables and transfer model as D79 (tinixai, 1.22 million listings 06/2025-03/2026, shifted to 03/2026 with the city slopes of the hedonic index): compact columns +0.33, all columns +0.40, all + transfer model **+0.87** on the reference. *Licence:* `tinixai/vietnam-real-estates` is published under **CC BY-NC 4.0** (Hugging Face metadata, checked 08/12/2026): non-commercial use with attribution, which the project and its README give. The two `QuangHoDev` datasets (used for the external nearest-neighbour prices in Hồ Chí Minh City, D80) and `MikeGreen2710/s1` declare **no licence**; the two Kaggle files of the time analysis were not checked. See README, "Data sources and licences".

**D101 · Poster type and pretrained embeddings are not used (decided by data quality and the inference conditions; the measurements are recorded)**
✅ Poster type stays out: the harmonised column (D91) means different things in the two sources (a Nhà Tốt business flag inferred from a missing key; the Alonhadat "chính chủ" mark on 11 of 2041 listings) and it is an attribute of the platform account, not of the house, which a user of the demo does not have. Measured anyway in the round-3 grid: +0.05 point. Embeddings (PhoBERT, e5): −0.06 to +0.01, as in D81. Both stay as reproducible steps of `run_round2.py`.

**D102 · Combination, ablation and tuning on version 2**
External priors + built coordinates (with the nearest-neighbour prices) **13.88%**; without the external priors 14.43% (they are still worth 0.55 point once the coordinates are present), without the coordinates 14.10% (0.22). Random search (`cat_te_wide`, 12 configurations, inner GroupKFold(3)) on the combination as it stood then, which used both coordinate sets: depth 10, learning rate 0.03, 3000 iterations, l2 1, random strength 1 (13.54% there, 13.84% with the stage-4 parameters). The simplicity rule of D99 was added afterwards and the combination was re-run with the built coordinates only, keeping these parameters without a new search (`--params-json`): **13.63%** per seed on the final features. A second, separate tuning round before the new sources was skipped because this one searches the same space on the final features.

**D103 · Final model = CatBoost + TE averaged over 5 seeds (a homogeneous ensemble); no ensemble across libraries**
Final features, per seed: CatBoost + TE **13.63%**, CatBoost 13.90%, HGB 14.03%, XGBoost 14.06%, LightGBM 14.19%; CatBoost + TE beats each of them in 14-15 of 15 folds (paired t p < 10⁻⁴). Ensembles of the top-k models: best top-4 13.55%, i.e. 0.08 point better than CatBoost + TE alone → below the threshold, so the rule "fewest models within 0.1 point of the best" keeps one library. The same model with different seeds is still averaged: 3-seed average 13.30% on dev (vs 13.63% per seed), 5 seeds for the test and the demo. *Wording:* "CatBoost + TE × 5 seeds", a homogeneous (seed) ensemble, not a single fit.

**D104 · Re-checks on the final features: no earlier decision changes**
`run_recheck.py`: tail weights α 0 / 0.5 / 1 → 13.63 / 13.71 / 13.81% (still no weights); Hồ Chí Minh City-only model 12.87% vs global 12.88% on the same rows (still one model); permutation importance by group (RMSE increase on the log scale): external priors 0.50, description text 0.09, area 0.03, legal status 0.02, nearest-neighbour prices 0.02, coordinates 0.015, floors/rooms 0.013, district/ward encoding 0.006. The external transfer prediction `ext_model_price_log` (= predicted log price per m² + log area) already carries location and area, which is why the location encodings and the area look small once it is present. Diagnostics (XGBoost on the final features, as in rounds 1-2): training 3.4% vs validation 14.1% median APE; learning curve 16.3% → 14.1% from 10% to 100% of the training houses, still falling.

**D105 · Test set of version 2, scored once (3955 listings, 5 seeds): median APE 12.69%**
Configuration frozen on dev (`qc/model_round2_final.json`) before scoring; nothing was changed afterwards. Results (`qc/model_holdout_results_r3.csv`): medAPE **12.69%**, within ±20% **68.8%**, within ±10% 40.1%, R² (log) **0.898**, MAPE 19.4%, MAE 1974 / median AE 694 million VND, median bias −0.7%. Price extremes: cheapest tenth **+15%**, most expensive tenth **−11%** (shrinkage to the mean, unchanged by every round; a limitation). Segments 3 / 10 billion: accuracy 88.3%, macro-F1 0.865, no low ↔ high confusion. 80% interval: raw quantiles 58.5% → CQR **83.9%**, but wide (median width 91% of the predicted price) and short at the extremes (D1 66%, D10 70%).
*Subgroups (`qc/model_holdout_subgroups_r3.csv`):* not matched with an external listing (D106) **12.97%** (3486 rows); no near-copy in dev (same street, floors, bedrooms, area within 5%, price not used; `qc/leak_twins.csv`) **13.09%** (3535 rows); neither **13.30%** (3161 rows). Rows with a near-copy are predicted better (9.7%) in the test set and equally in the dev folds (10.8% vs 14.0%), so the dev-to-test comparison is not distorted by them; whether they are re-posts that `split_group` missed or genuinely similar houses (row houses of one project) cannot be told. *Not claimed:* that leakage is fully excluded.
*Demo conditions (`qc/model_demo_eval.csv`, through the predictor):* only the form's fields 13.03% (within ±20% 68.1%, coverage 84.8%); with the built coordinates the demo needs no typed coordinates. *Reference point (`qc/noise_floor.csv`):* predicting each listing of a `split_group` with ≥ 2 listings by the median price of its other listings gives 3.7% (30.6% identical prices) and 10.8% when the identical prices are left out (within ±20% 66.3%). This is a reference for the spread of asking prices of one house, not a lower bound of the error (groups may join different houses; identical re-posts give zero).
*Test vs dev:* the test (12.69%) is better than the dev mean per seed (13.63%) and the dev 3-seed average (13.30%); the final fit uses all dev rows (each dev fold uses 80%) and 5 seeds; the rest is split-to-split variation.

**D106 · Overlap with the external data: about 4% of our listings may already be in it; reported, not removed**
`src/model_check/ext_overlap.py`: 11.4% of our listings have an external listing on the same street with the same asking price and the land area within 2%; placebo copies of our listings with the area moved by ±10% match 7.3-7.6% by chance, so roughly 4% are likely the same house (the price placebo, which breaks round prices, gives 1.7-2.1% and would overstate the share). The external listings are all from 06/2025-03/2026, our matched listings from 10-12/2026: if the same, the house was listed again months later. On the test set: matched rows 10.1% (469), not matched 12.97% (3486). *Not claimed:* that a matched listing is the same house, nor that the 2.8-point gap is caused by re-listing (matched listings are also on streets with many external listings). ❌ Remove matched listings from the external tables: the decision was not taken on dev before the test, and the not-matched result is reported instead.

**D107 · The predictor reproduces the test predictions exactly (fixed after the test scoring; no change to the method or the model)**
The first `predictor.py --check` differed from `run_holdout.py` by up to 4.5% (mean 0.2%) on 300 test listings. A column-by-column comparison of the two feature matrices for all 3955 test listings found two implementation differences: (1) `knn10_z` differed on 2571 rows: training queries the 30 nearest dev listings once and takes the first 10, the predictor queried 10 directly; built coordinates are street centroids, so many dev listings are equidistant and BallTree breaks such ties differently for different k; (2) `length_m` on 2 rows: the predictor filled a missing length from the description without the agreement rule of the cleaning notebooks (other side within 0.3 m). Both are fixed in the predictor to follow the pipeline that trained the model. After the fix: zero difference on all 3955 rows, zero feature difference; demo condition 13.04% → **13.03%** (coverage 84.7% → 84.8%); the test scoring itself is unaffected (it does not use the predictor). Logs: `logs/predictor_feature_diff*.csv` on the run machine.

**D108 · Removed from the main text and the demo (kept in the code and in this log)**
The drift adjustment (D61, D76) is no longer offered in the demo: the forward test on the external data supports a 3-month extrapolation within one source (Hà Nội bias −7% → +0.7%, error −0.15 point), but nothing can check an extrapolation beyond our own collection months; the demo states the price level of 10-12/2026 instead (`src/model/drift.py` stays). The Gaussian-mixture check of the 3 / 10 billion thresholds stays in notebook 05 but not in the report: the thresholds are chosen as round, easy-to-use numbers. The target log(price per m²) (D73), the poster type (D101), embeddings (D81), tail weights (D69), the Hồ Chí Minh City-only model (D75) and the coordinate variants (D99) are reported in this log only.

## 4. Rules against label leakage when modelling

**Must not go into X** (contains or is derived from the price):

| Column | Reason |
|---|---|
| `price_per_m2_vnd` | = price / area → multiplying back gives the answer |
| `price_raw` | original price string |
| `outlier_price_per_m2` | computed from price per m² |
| `title`, `description` (verbatim) | often contain the price figure; use only through the filtered `txt_*` flags |
| `url`, `listing_id`, `listing_uid`, `house_group_id` | identifiers, not features (`house_group_id` is used for `groups`) |

**Usable but must be learned inside the CV loop** (to avoid indirect leakage): target encoding of `ward`/`street`/`district_old`; price statistics by area; reselecting the `txt_*` flags (D41).

**Imputation / encoding / scaling → learn on the train set, then apply to test:** medians for imputation, category lists for one-hot/target encoding, mean/std for z-score. Gradient-boosted trees can take NaN as is.

**How to split the data:** `GroupKFold` or `GroupShuffleSplit` with `groups = house_group_id`; also try a split by `posted_date` despite the short span; report errors by province group/house type (because of the 72% Hồ Chí Minh City skew).

---

## 5. Mapping to the lectures

| Lecture (slides) | Content | Where we applied it |
|---|---|---|
| L3 · *Recall: insight-driven DS methodology* | Loop cleaning/integration ↔ exploration ↔ collection | The whole 01-04 structure; section 6 (decisions changed after verification) |
| L3 · *Data quality problems / taxonomy* (value-level, value-set, record, relation, multi-table) | Classifying data errors | Value-level: typos `10,m`, `tỷ/m²`; value-set: synonyms `Nhà mặt tiền`/`Nhà mặt phố, mặt tiền`; record: duplicates, rental listings; multi-table: two sources with different schemas/units/representations |
| L3 · *What is data cleaning* (missing, noisy, inconsistent) | Three task groups | D17-D28 (missing/noisy), D29-D38 (consistency) |
| L3 · *Manage missing data* | Drop record / fill by hand / constant / mean / class mean / most probable value | D17, D23 drop; D31-D32 deliberately empty; D40 take from another source within the same listing; **no** statistical imputation yet (left to the modelling step, learned on train) |
| L3 · *Manage noisy data* | Binning, clustering, regression, outlier detection | D20, D48 (outliers by grouped IQR, no blind deletion) |
| L3 · *Manage inconsistent data* | Fix with external references/functional constraints | D26 (constraint width×length≈area), D38 (look up the unit type from the reference source) |
| L3 · *Methodology for data cleaning* | Extract fields → normalise → fix at value level → fix at relation level | Structure of notebooks 01/02 |
| L3 · *Data integration* (heterogeneity, mediated schema, wrappers, ETL) | Many sources with different schemas, units, representations | 03: common schema, reconciled representations, cross-source dedup; the shared module ≈ a unifying "wrapper" |
| L3 · *Data normalization* (min-max, z-score) | Scaling | Deliberately **not** done in cleaning (D21; section 4) |
| L4 · *EDA is an iterative process / strategy* | Each variable first, then relations; charts before numbers; recognise attribute types | Notebook 04 (A0-E); the "two ends of the distribution" part |
| L4 · Box plot, histogram, skewness | Descriptive charts | `fig_ppm2_by_source.png`, `fig_price_distribution.png`, skewness 15 → 0.3 |
| Lab 2 | `info/describe/unique`, encoding, scaling, X/y | Table A0; D31 (no blind `LabelEncoder`); section 4 (X/y, train/test) |

---

## 6. Things we got wrong at first and fixed

| # | Initial mistake | Found thanks to | Fix |
|---|---|---|---|
| 1 | Unticked box = 0 | Descriptions still mention the amenity in 7-18% of unticked listings (04, section C) | Empty |
| 2 | Dropped every listing with "cho thuê" (for rent) in the title and no "bán" (sale) → **wrongly dropped 10 house sales** ("…đang cho thuê 20tr/tháng", currently rented out at 20 million/month) | Reading the dropped listings | Only drop titles that **start with** "cho thuê" or contain "sang nhượng" (business transfer); 2 listings dropped |
| 3 | Values translated to English | Your request | Keep Vietnamese |
| 4 | Conclusion "Alonhadat prices are higher because of more frontage houses" | Compared within province × house type: still 1.46×; within ward × house type: 1.15× | Correct conclusion: Alonhadat concentrates in more expensive wards |
| 5 | 32 flags from the description | Residual analysis (R² 0.448 → 0.561; 9 flags |t| < 4) | 23 flags |
| 6 | Rental-income regex read "5m" (metres) as 5 million | Reading samples | Removed the unit `m` from the regex |
| 7 | `float` (`6.0`) for integer columns | Your request | `Int64` + `float_format` |
| 8 | Dropped `price_string` | Traceability principle | Kept as `price_raw` |
| 9 | You still saw English values although the file was correct | The file on disk was already Vietnamese; the kernel/IDE kept an old copy | `importlib.reload` at the top of the notebook; restart the kernel |

---

## 7. Defence questions and short answers

**Why not fill empty cells with 0 or the mean?**
Because an empty cell here means "not declared", not "absent" (D31-D32; 7-18% of unticked listings still mention the item in the description). Filling with 0/mean creates false information. Imputation (if needed) is left to the modelling step, learned on train.

**Why not collect apartments, land, offices?**
The target is housing prices; those types have inherently high missingness in floors/bedrooms (land 65-100%) and a different pricing mechanism (D30). The crawler therefore filters by the site's property-type field and never saves them.

**Why not delete price per m² outliers by IQR?**
The upper tail is real central frontage houses (Phan Chu Trinh, Nguyễn Huệ, Pasteur at 1.5-2 billion/m²). Only obvious errors were deleted after opening each case ("599,999 tỷ", "830 tỷ" for 19.5 m²); the rest are flagged (D20, D48).

**Why keep Vietnamese values?**
They are the data as in the source and can be compared directly with the website; only synonyms between the two sites are merged so the same meaning is not split in two (D29).

**Can the two sources be merged? Is the price gap between them a concern?**
They can be merged after reconciling representations (D36, D38) and removing duplicates (D46). The overall 1.41× gap is not due to house-type composition (still 1.46× within province × house type) but to location: 1.15× remains within ward × house type.

**Is the cross-source duplicate matching rule trustworthy?**
Measured: in the matched pairs, width agrees 95.5%, length 92.1%; the two sites enter these independently, so agreement is very unlikely for two different houses. ≈ 5% may be wrong; affects only 101/23000 listings (D46).

**Why 23 flags and not 32 or 10?**
Chosen by measurement: R² 0.448 → 0.561 with 32 flags, 0.560 with 23 flags; the remaining 9 flags have |t| < 4 (D41). We acknowledge the selection used the whole dataset, a small leakage; it will be repeated on train.

**Why regex and not an NLP model/LLM or geocoding?**
Each flag is explainable and checkable, no external service, fully reproducible (D39). Limit: only knows "mentioned". Upgrade path: geocoding.

**Does the time factor (posting date) go into the model?**
No (D53). No price drift seen in ~2 months (Spearman 0.008); training on older listings and predicting the newest 20% gives median APE 16.5% (vs 16.2% with a random split), bias +0.45%; adding the posting date does not help (16.6%). Tree models do not extrapolate in date, so this variable only memorises the 2-month snapshot. Real time risk (market change) is handled by periodic retraining and time-based checks.

**How are similar listings with different posting dates or prices handled?**
Only exact duplicates (same price + area + ward + description) or cross-source duplicates are deleted; listings with the same street + area but a different price/date are kept and given a `house_group_id` so train/test is split by group (D54). When measured, later listings' prices do not fall one-directionally (27.6% identical, 33.3% higher, 39.1% lower), so they cannot be treated as "the same house cutting its price".

**Is `posted_date` the first posting date?**
For Alonhadat it is the posting date; for Nhà Tốt it is the latest refresh (`list_time`); 19.5% of listings were refreshed > 7 days after first posting (D51). Small effect within the 2-month window but must be stated in the report.

**What biases does the data have?**
72% Hồ Chí Minh City; 92% from Nhà Tốt; only about 2 months (time trends cannot be learned); asking price ≠ transaction price; only listings still visible at crawl time.

**How do we avoid label leakage when modelling?**
Do not use `price_per_m2_vnd`, `price_raw`, `outlier_price_per_m2`; split with `GroupKFold` by `house_group_id`; encoding/imputation/scaling learned on train (section 4).

**Why should the target be log(price)?**
Raw price skewness 15 → 0.3 after log; percentage errors suit a market with many price tiers better (D21).

**Why encode legal status as a self-defined `legal_level` instead of `LabelEncoder`?**
`LabelEncoder` sorts alphabetically, not by legal level (as the lab noted); `legal_level` keeps a meaningful 0-3 order and empty stays empty (D31).

**Why keep `district_old` when only the new address is needed?**
An intermediate level between province and ≈ 600 new wards, useful for grouping/encoding; the column is named "old" so there is no confusion; can be dropped if not needed (D35).

**Why is `usable_area_m2` empty for Alonhadat?**
The source does not have this field; kept empty by design (A.B2: 100% missing = missing by source, not an error).

**Can floor counts from the two sources be compared directly?**
Carefully: in same-house pairs they agree only 77% (the two sites count ground/mezzanine floors differently); use `source` or check separately when analysing floors.

**Why not convert all addresses to the new ones?**
The external data (2023-03/2026) has only old addresses, even listings after 01/07/2025 (measured: numbered wards do not decrease, still all 63 provinces); no official old→new ward table is used (D94). The key new province + old district covers 98.7-100% and is enough to control for region (D56).

**Which boundary changes were handled?**
Two: 63→34 provinces (deterministic table, D57) and Quận 2/9/Thủ Đức → Thủ Đức City in 2021 (D58). Ward mergers are not converted.

**Should time go into the model?**
Yes, but as a drift adjustment, not as a raw feature (D61). In tinixai, region-controlled prices rose 14.1% (Hà Nội) and 4.9% (Hồ Chí Minh City) over 9 months; a model without time is biased −7.1% in Hà Nội; the adjustment brings it to +0.7% but per-house error barely changes (18.45% → 18.30%).

**Can prices be compared between 2023, 2025 and 2026?**
Not directly: three windows from different sources, the jump is confounded with the source gap (≥ ±10% in the Hồ Chí Minh City test). Only interpret trends within each window; the two gaps 05/2024-05/2025 and 04-10/2026 have no data.

**Why not use interest rates, the pandemic, supply and demand as variables?**
Only three disjoint windows, each with a single value of the macro variable, so the model cannot separate its effect; these variables also coincide with the general trend. Used at the level of qualitative explanation.

**What changed between data version 1 and 2?**
Nhà Tốt was crawled again with coordinates and sliced by district (24705 raw listings), Alonhadat got 100 listings and the house-type filter at crawl time, and 8 columns were added (coordinates, who posted). Merged table 23139 × 68 → 26282 × 76. The model results of D64-D85 belong to version 1 and have to be recomputed (README, note at the top).

**Why were coordinates not collected the first time, and why now?**
The first crawl followed the limits of the supplied example (D01). Location explains ≈ 70% of the price variance and the API gives the coordinates of the house itself, so the team decided to collect them (D86). The rate limit and the rule of not collecting seller data are unchanged.

**Why do only 67% of the Alonhadat listings have coordinates?**
Alonhadat has only a text address. We geocode the street + district with OpenStreetMap and keep a point only if it agrees with Nhà Tốt coordinates on the same street (≤ 2 km) or the same district (≤ 10 km); 24% of the comparable points were more than 2 km away and were rejected (D90).

**Is `company_ad` useful?**
It is informative but confounded by location: raw median price/m² is 20% higher for business listings, within the same ward it is 6% lower (D91). Whether it helps a model is a modelling question; the EDA only shows that it is not zero.

**Why two crawlers for Alonhadat?**
They are complementary and share one parser (D93): `requests` for light unattended top-ups, Selenium in visible Chrome when a person has to answer a verification. Both stop at the site's access limit.

---

## 8. File map

| Path | Content |
|---|---|
| `data/raw/alonhadat_raw.csv`, `nhatot_raw.csv` | Crawled data (never edited) |
| `data/processed/alonhadat_clean.csv`, `nhatot_clean.csv` | Cleaned data per source |
| `data/processed/housing_merged.csv` | **Merged table (26282 × 76)** |
| `data/processed/data_dictionary.csv` | Column descriptions, types, % missing per source |
| `data/processed/*_cleaning_log.csv`, `merge_log.csv` | Rows dropped at each step |
| `data/processed/qc/A0_…E2_*.csv` | Evidence tables from notebook 04 |
| `docs/cleaning_integration_report.md` | Progress and results report |
| `docs/decision_log.md` | **This document** |
| `docs/figures/*.png` | Charts used in the report |
| `src/collect/*.py` | Crawl code (`crawl_nhatot.py` with `--area-v2`, `append_new_nhatot.py`, two Alonhadat crawlers) |
| `src/clean/common.py`, `text_features.py` | Shared parse/normalisation/extraction functions |
| `src/clean/add_extra_fields.py` | Coordinates and poster-type columns for the three cleaned tables (D86-D91) |
| `src/external/geocode_alonhadat.py`, `data/external/alonhadat_geocode_osm.csv` | OpenStreetMap geocode of Alonhadat streets (cache, D90) |
| `src/model_check/extra_fields_check.py` | EDA of the new fields (`qc/extra_fields_*.csv`) |
| `src/external/*.py` | External data: old/new addresses, shared table, monthly price index, time-based checks |
| `docs/external_data_and_time.md` | External data, address and time documentation (D55-D63) |
| `notebooks/01-04_*.ipynb` | Runnable notebooks with step-by-step explanations |
| `src/clean/house_groups.py` | `split_group`, the last cleaning step (D96) |
| `src/model/` | Modelling code: comparison, post-processing, baseline steps, new information sources, diagnostics, re-checks, test, predictor (D64-D85, D95-D108) |
| `src/model_check/coords_audit.py`, `coords_signal.py` | Audit of the source's coordinates and the residual signal of neighbours (D99) |
| `src/model_check/leak_twins.py`, `ext_overlap.py`, `noise_floor.py` | Near-copies in dev, overlap with the external data and test subgroups, reference spread of asking prices (D105, D106) |
| `data/processed/qc/model_*.csv`, `leak_twins.csv`, `ext_overlap_*.csv`, `noise_floor.csv` | Modelling results on data version 2; `qc/v1/` holds version-1 results |
| `notebooks/05-07_*.ipynb` | EDA, modelling walkthrough (dev set), evaluation (test set) |

**Rerun order:** 01 → 02 → 03 → 04 (if you see English values or `.0`, restart the kernel and rerun in order).
