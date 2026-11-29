# Report: Collecting, cleaning and integrating house price data from Alonhadat and Nhà Tốt

> Course: Introduction to Data Science (IT4142E) · Problem: **predicting the asking price of houses for sale**
> Scope of this report: from **data collection → cleaning → integration → post-integration quality checks**. Formal EDA and modelling are the next steps.
> **The document that explains "why A instead of B" for every decision: `decision_log.md`.**
> Source code: `src/collect/` (crawling), `src/clean/` (shared functions), `notebooks/01…04`. Numerical evidence: `data/processed/qc/*.csv`, figures: `docs/figures/*.png`.

---

## 0. Summary

| | Alonhadat | Nhà Tốt | Combined |
|---|---:|---:|---:|
| Listings collected (raw) | 2 149 | 21 673 | 23 822 |
| Listings after cleaning | 2 046 | 21 194 | |
| Listings in the merged table (after removing 101 cross-source duplicates) | 1 945 | 21 194 | **23 139** |
| Columns in the merged table | | | **68** |

**Three main messages**

1. **Every cleaning step is tied to a finding from the data**, not done out of habit. For example: an "unticked" box on Alonhadat does *not* mean "absent" (7–18 % of unticked listings still mention that amenity in the description), so it is left empty instead of being set to 0; listings with price/m² > 2 billion were removed as input errors (e.g. "599,999 tỷ" instead of 59.9 billion), not as genuinely expensive houses.
2. **The two sources can be merged but are not homogeneous.** The gap in median price/m² between Alonhadat and Nhà Tốt (≈ 1.4×) is **not** caused by a different mix of house types; it shrinks to ≈ 1.15× when we compare within the same *ward × house type* → the main cause is that Alonhadat concentrates on more expensive wards. Fine-grained location is the key factor.
3. **The data is ready for EDA and modelling, but with constraints**: heavily skewed towards Ho Chi Minh City (72 %) and towards Nhà Tốt (92 %); many fields are missing structurally (not at random); one house can appear several times → train/test must be split by group (`house_group_id`).

---

## 1. Where this step sits in the process

In the course's *insight-driven DS methodology* diagram, the block **Data cleaning – Data pre-processing – Data integrating** sits between *Data collection* and *Data exploration & visualization*, but the arrows **point backwards** too, showing that the steps form a **loop**: exploring the data exposes problems that need cleaning, and after cleaning we have to explore again to verify.

This report is therefore organised as *finding → decision → verification* instead of a list of operations. For every anomaly (empty cell, odd price, duplicate listing) we asked ourselves: *does it come from the way the data was collected or entered, or from a real property characteristic?* The answer decides how it is handled.

The technical frame follows lecture L3: field extraction → normalisation → fixing value-level errors → fixing record-level errors (duplicates, implausible records) → handling missing, noisy and inconsistent data → integrating several sources (handling differences in schema, units and the representation of the same entity).

---

## 2. Data collection

### 2.1 Sources and method

| | Alonhadat | Nhà Tốt |
|---|---|---|
| Source type | Website of houses for sale, HTML | Public listing API (`gateway.chotot.com/v1/public/ad-listing`) |
| Collection method | `crawl_alonhadat.py` (Selenium/Chrome), `crawl_alonhadat_requests.py` (requests + BeautifulSoup); list page → detail page; price, area and address sit in the summary block at the end of the description, so they are split out with `split_description` | `crawl_nhatot.py`: ≤ 50 listings per call, ≥ 3 seconds between calls, checkpoint (sqlite) to resume |
| Privacy | — | All seller/account identifiers, photos and coordinates dropped |
| Stored values | Strings as displayed (`"11,5 tỷ"`, `"125 m²"`, `---` = empty) | **Raw API values**: categories are **numeric codes** (`house_type = 1…4`…), nested lists/objects are JSON |
| Size | 2 149 listings × 22 columns | 21 673 listings × 37 columns |
| Posting period | 03/12/2025 – 25/11/2026 (2 137 of 2 149 listings in 11/2026) | 22/09/2026 – 20/11/2026 |

### 2.2 Consequences of the collection method for cleaning

* The two sources have **different schemas and different value types** (Vietnamese strings ↔ numeric codes) → we need a shared renaming + decoding + normalisation table (sections 5, 7).
* Alonhadat uses `---` and `_` instead of empty cells → `isna()` reporting 0 missing values is **wrong**; the placeholder symbols must be counted as well.
* Nhà Tốt keeps raw API values, so they can be **decoded exactly from the data itself** (see `feature_params`, section 6.2).

### 2.3 Inherent limitations of the collected data (cannot be fixed by cleaning)

* **Asking prices, not transaction prices.** The model will estimate asking prices.
* **A single snapshot** (about 2 months, mostly November 2026): not long enough to learn time trends.
* **Only listings still visible** at crawl time (survivorship bias) and **geographic skew**: Ho Chi Minh City accounts for 72 % of all listings.
* **Two sources of very different size** (Nhà Tốt ≈ 10× Alonhadat).

---

## 3. Raw data survey: post-import checklist

Goal: separate **import/parsing errors** from **data missing at the source**. (Notebook 04, section A; `qc/A_import_check.csv`.)

| Indicator | Alonhadat | Nhà Tốt |
|---|---:|---:|
| Number of rows | 2 149 | 21 673 |
| Duplicate listing ids / duplicate URLs | 0 / 0 | 0 / 0 |
| Price parsed as a number | 2 147 | 21 673 |
| &nbsp;&nbsp;of which price per m² (needs multiplying by area) | 6 | – |
| &nbsp;&nbsp;of which "x tỷ / m²" (typo) | 1 | – |
| Price "Thỏa thuận" (negotiable) | 2 | 0 |
| Unparseable price (other than "Thỏa thuận") | 0 | 0 |
| Unparseable area | 0 | 182 |
| Listings flagged `is_price_not_valid` by the platform | – | 205 |
| Description identical to another listing | 24 | 62 |

**Reading the results.** No duplicate listing ids → the crawl did not repeat itself. The problems are not in the import but in the **content**: inconsistent price formats on Alonhadat; prices flagged as suspicious by the platform and missing areas on Nhà Tốt; **the same description appearing under several listing ids** (one house posted several times, see section 9.5).

---

## 4. Design principles of the cleaning pipeline

1. **Never modify raw files**; every output goes to `data/processed/`. Keep traceability: `source`, `listing_id`, `url`, **`price_raw`** (the original price string, e.g. `"5,2 tỷ"`), `filled_from_text` (which fields were filled from the description).
2. **Missing information ≠ value 0.** Undeclared cells stay **empty**; a number is assigned only when certain.
3. **Distinguish "errors" from "real exceptions".** Clear errors (typos, non-residential property, rental prices) → remove or blank; statistical outliers may be real (street-front houses downtown) → **flag, do not delete**.
4. **Categorical values keep the source wording** (Vietnamese); only **column names** are English. Synonyms across the two sources are merged only so that the same meaning is not split into two groups.
5. **One shared set of functions** (`src/clean/common.py`, `text_features.py`) for both sources → identical conventions.
6. **A log of rows removed** at every step (`*_cleaning_log.csv`) so the report has concrete numbers.
7. **Data types that match the nature of the data**: integer columns (price, number of floors, number of rooms, 0/1 flags) are stored as **integers** (no `.0`); decimal columns (area 52.5; width 4.5) stay floating point.

---

## 5. Cleaning by problem group: finding → action → evidence

### 5.1 Column structure and names

| Finding | Action | Evidence |
|---|---|---|
| The two sources use different column names/languages | Rename to unified English names, **unit moved into the column name** (`land_area_m2`, `price_vnd`, `width_m`); cells contain numbers only | Renaming tables in notebook 01 section 2, notebook 02 section 4 |
| Nhà Tốt has 4 constant columns (`category_name`="Nhà ở", `type`="s", `status`="active", `size_unit_string`="m²") | Drop | `nunique()=1` |
| `price_million_per_m2`, `original_price`, `price_diff`, `orig_list_time` are derived values or price history | Drop; price/m² recomputed with **the same formula** for both sources | |
| `is_main_street` (Nhà Tốt) is 49 % missing **and contradicts** `house_type` (6 933 *alley* houses have `True`) | Drop | Cross-tab in notebook 02 section 3 |
| `street_number` is 84 % missing and contains **phone numbers** | Drop | |
| `chinh_chu` (Alonhadat, "owner-direct"): 14 of 2 149 rows have a value (0.7 %) | Drop; replaced by the flag `txt_owner_direct`, which was finally removed too because it carries no price signal | `value_counts` |
| `feature_params` (JSON) | Split into 8 columns, **cross-checked against the existing columns (97–100 % match)** → it is just a repackaging; used as the **decoding table** code → label, then dropped | Notebook 02 section 2.2 |

### 5.2 Price (target variable)

| Finding | Action | Evidence |
|---|---|---|
| Alonhadat: 4 price formats (`11,5 tỷ`, `900 triệu`, `117 triệu / m²`, `Thỏa thuận`) | Function `parse_price_alonhadat`: tỷ (billion) / triệu (million) → VND; `triệu / m²` → **multiplied by area** (6 listings); "Thỏa thuận" → empty, then removed (2 listings, no label) | Table A |
| "2,3 tỷ / m²" for a 51 m² house | Treated as the **total price** (the title says "giá 2,3 tỷ"); land does not sell for billions per m² | 1 listing |
| Rental or business-transfer listings ("Sang nhượng quán BBQ… 700 triệu", "Cho thuê đất…") | Remove listings whose title **starts with** "cho thuê" (for rent) or contains "sang nhượng/sang quán" (business transfer) without "bán" (for sale); do **not** remove house-sale listings whose title says "đang cho thuê 20tr/tháng" (currently rented at 20 million/month), because that is useful information | 2 listings removed (the first version wrongly removed 10; fixed) |
| Nhà Tốt: `is_price_not_valid = True` | Remove (the platform itself flags the price as wrong; not usable as a label) | 205 listings |
| Price < 100 million (e.g. Nhà Tốt minimum 2.29 million; "50 triệu" for 140 m² is rent or an input error) | Remove | 1 Alonhadat listing, 4 Nhà Tốt listings |
| Price/m² outside [1 million; 2 billion] | Remove. **Removed listings were checked**: "599,999 tỷ" (actually 59.9 billion), "830 tỷ" for a 19.5 m² house ("nhà nhỏ nhắn", a tiny house), "560 tỷ" for a single-storey house in Huế = input errors; the low end is garden land of 1 000–3 300 m² | 13 Nhà Tốt listings (`qc/D3_threshold_audit.csv`) |
| Price is extremely right-skewed: skewness ≈ **15**, after log ≈ **0.3** | Keep the price as is; **recommend predicting log(price)** in the modelling step | Figure `fig_price_distribution.png` |

![Distribution of price and price/m²](figures/fig_price_distribution.png)

### 5.3 Area, dimensions, floors and rooms

| Finding | Action | Evidence |
|---|---|---|
| Nhà Tốt's `size` is the **land area**, `living_size` is the total floor area | Named `land_area_m2` / `usable_area_m2`; price/m² is computed on **land area** for both sources | width × length ≈ `size` (median ratio 1.00); median `living_size/size` ≈ 2 |
| Nhà Tốt is missing the area for 182 listings | Remove (the most important feature is absent) | |
| Mistyped dimensions (`10,m`, `4m5m`, `3,5/6m`, `17mm`) | Strict parsing with `parse_meters`; ambiguous strings → **empty** (better missing than wrong) | |
| width × length deviates from land area outside [0.5; 1.8] times | The pair is treated as a wrong entry → both blanked | 40 Alonhadat listings, 295 Nhà Tốt |
| 612, 246… floors; 345… bedrooms; `floors = 0` | Floors ∉ [1; 20] → empty; bedrooms > 20 → empty; 11–20 collapsed to **11** (Nhà Tốt encodes "more than 10 bedrooms" as 11) | Alonhadat: 3 abnormal floor counts + 40 abnormal bedroom counts |
| Implausible `living_size` (min 0; up to 3 636 times the land area) | < 10 m² or > 15 × land area → empty | 22 listings |
| Road width 0 m or 230 m (Alonhadat) | Outside [1; 60] → empty | |
| Land area outside [10; 5 000] m² (agricultural plots, 1 m²) | Remove | 17 + 8 listings |

### 5.4 Address

* **Nhà Tốt's `_v3` fields = the new administrative address after the 2025 mergers** (evidence: Bình Dương → TP.HCM, Long An → Tây Ninh; 12.1 % of listings change province between the old and the v3 version). Only the new version is used: `province`, `ward`, `street`. Alonhadat: `dia_chi` is the new address, split by the pattern "[house number], Đường X, Phường Y, Tỉnh".
* We keep **`district_old`** (the old district, from `area_name` / `dia_chi_cu`): there are > 600 new wards/communes, which is quite fine-grained, while the old district is a useful intermediate level for EDA. It can be dropped if not needed.
* **Text normalisation so that the two sources match** (based on errors actually encountered): the character `Ð` (U+00D0) ≠ `Đ` (U+0110); tone mark position (`Hoà` ↔ `Hòa`, `Thuý` ↔ `Thúy`, but keep `Hoàng`, `Huỳnh`, `Quý`); drop the prefixes `TP`, `Đường`, house numbers, alley prefixes; user-typed street names (`tô ngọc vân`, `Xa lộ hà nội `) → Title Case; phone-number strings that are not street names → empty.

### 5.5 Categorical values (kept in Vietnamese)

| Column | Alonhadat (original) | Nhà Tốt (original, after decoding) | Value in the merged table |
|---|---|---|---|
| `property_type` | Nhà mặt tiền | Nhà mặt phố, mặt tiền (code 1) | **Nhà mặt phố, mặt tiền** (street-front house) |
| | Nhà trong hẻm | Nhà ngõ, hẻm (code 3) | **Nhà ngõ, hẻm** (alley house) |
| | Biệt thự, nhà liền kề | Nhà biệt thự (2) + Nhà phố liền kề (4) | **Biệt thự, nhà liền kề** (villa, terraced house) |
| `direction` | Đông Nam… | Hướng Đông Nam… | **Đông Nam**… (8 directions) |
| `legal_status` | Sổ hồng/ Sổ đỏ; Giấy tờ hợp lệ | Đã có sổ; Đang chờ sổ; Sổ chung / công chứng vi bằng; Giấy tờ viết tay; Không có sổ | **Sổ hồng/ Sổ đỏ** (title deed issued; = Đã có sổ); the other labels unchanged |
| `furnishing_status` | — | Bàn giao thô < Hoàn thiện cơ bản < Nội thất đầy đủ < Nội thất cao cấp | unchanged (Nhà Tốt only) |

* **Apartments, land, offices, hotels and boarding houses (64 Alonhadat listings) were removed.** Evidence (notebook 04, B1): these types have very high missing rates for floors/bedrooms (land: 65–100 %, offices 22 %, apartments 18 %) compared with town houses (5 %). They do not share the same attribute set and pricing mechanism as houses.
* `legal_level` (0–3: Không sổ < Sổ chung/viết tay < Đang chờ sổ/Giấy tờ hợp lệ < Sổ hồng/đỏ) is only a *derived column for convenient comparison*; the original value lives in `legal_status`.

### 5.6 Empty cells and tick boxes: empty does not mean 0

This is a decision verified with data (notebook 04, section C).

| Check | Result |
|---|---|
| Alonhadat: % of descriptions mentioning the amenity, by ticked / unticked box | Garage/parking: **24 %** vs **18 %**; kitchen: 21 % vs 16 %; rooftop: 16 % vs **7 %** |
| Empty legal status: % of descriptions still mentioning "sổ hồng/đỏ" (title deed) | Alonhadat **26 %** (vs 42 % in the group with a deed); Nhà Tốt **32 %** (vs 51 %) |
| Nhà Tốt: listings mentioning "hẻm xe hơi" (car-accessible alley) without the box ticked | 2 025 / 5 443 listings (37 %) |

**Conclusion:** an unticked or undeclared box means *unknown*, not *confirmed absent*. **Action:** `check` → **1**, `---` → **empty** (not 0) for `has_*` (Alonhadat) and Nhà Tốt's characteristic boxes (`alley_car_accessible`, …); empty `legal_status` stays empty. Whether to fill in "Unknown" or add a missing indicator column is decided at modelling time. *(Our first version assigned 0; corrected after this check.)*

### 5.7 Personal information

Phone numbers in titles/descriptions (20 Alonhadat listings, 603 Nhà Tốt listings) were replaced with `[PHONE]`; Nhà Tốt's `street_number` was dropped.

### 5.8 Log of rows removed

| Step | Alonhadat | Nhà Tốt |
|---|---:|---:|
| Keep residential types (drop apartments, land, offices…) | −64 | – |
| Rental / business-transfer listings | −2 | – |
| `is_price_not_valid` | – | −205 |
| Missing area | – | −182 |
| Within-source duplicates (price + area + ward + description) | −17 | −67 |
| No price ("Thỏa thuận") | −2 | – |
| Price < 100 million | −1 | −4 |
| Area ∉ [10; 5 000] m² | −17 | −8 |
| Price/m² ∉ [1 million; 2 billion] | 0 | −13 |
| **After cleaning** | **2 046** (95.2 %) | **21 194** (97.8 %) |

---

## 6. Source-specific normalisation

### 6.1 Alonhadat
Handle the placeholder symbols `---`/`_`; parse price/area/dimensions; split the address into street–ward–province; convert `check` cells; normalise direction and legal status; `dd/mm/yyyy` → date. (Notebook `01_clean_alonhadat.ipynb`.)

### 6.2 Nhà Tốt: decoding from the data itself
`feature_params` contains the text labels of the numeric codes. Instead of typing a code table by hand, we **built the decoding table from the data** and checked that it is single-valued (each code ↔ exactly one label, 100 % purity), avoiding mistakes. The field `pty_characteristics` is a list of codes (multi-label) → split into 8 columns 0/1/empty (car-accessible alley, widening to the back, narrowing to the back, affected by planning, no completion permit, dilapidated, land not converted to residential, other). `list_time` (epoch ms) → Vietnam date-time. (Notebook `02_clean_nhatot.ipynb`.)

---

## 7. Extracting information from descriptions ("near which area?")

Descriptions contain relative-location information and house condition that the structured columns do not have.

**Method** (regex, no external API), applied **identically to both sources**:

1. Normalise the text (NFC, unified tone marks, lower case) and **cut the description at the phrase "một số căn tương tự…"** (some similar houses…), because the rest describes other houses.
2. **Mine the phrases "gần/sát/cạnh/đối diện + X"** (near/next to/beside/opposite + X) to see what sellers mention (market, school, park, Mỹ Khê beach, AEON Mall, Phú Mỹ Hưng, airport…) → keyword groups chosen from real data.
3. Create location flags `txt_near_*`, attribute flags `txt_*`, and the number `rental_income_vnd_month` (monthly rental income stated in the description; 345 Alonhadat listings, 1 905 Nhà Tốt listings).
4. **Verified imputation** of fields that are often left blank (width × length, bedrooms, toilets, road width): only fill when the original column is empty; width × length must be ≈ land area (0.6–1.6 times); every filled cell is recorded in `filled_from_text`.

**Flags chosen by measurement, not by intuition.** Initially there were 32 candidate flags. A linear model of log(price/m²) on *province + house type + log(area) + source* has R² = **0.448**; adding the 32 flags → **0.561**. For each flag, we computed the difference in *residuals* between listings with and without the flag (t-stat) and **removed 9 flags with |t| < 4** (near hospital, near airport/bus station/railway station, garage, new house, garden, title deed, owner-direct, old house, planning). The 23 remaining flags give R² = 0.560 (no signal lost). Measurement table in notebook 03, section 7.3.

| Group | Flags kept (23) |
|---|---|
| Location (8) | near market, supermarket/shopping centre, school, park/lake, river/sea, national highway/boulevard, city centre, industrial park |
| Attributes (15) | car-accessible alley, corner lot, furnished, elevator, swimming pool, rooftop, suitable for business, currently rented, serviced apartments/boarding house, completion permit, urgent sale, negotiable, widening to the back, through alley, bank loan support |

**Limitations to state in the report**
* A flag only says "mentioned", it **does not measure real distance**; the regex still has small noise (e.g. "ngay trung tâm Nguyễn Đình Chiểu" is a street name).
* Some flags (rooftop, elevator) may be measuring "big house / many floors" rather than a direct effect on price → to be checked in EDA.
* Nhà Tốt descriptions and structured boxes only **partly overlap** (≈ 63 % of listings mentioning "hẻm xe hơi" have the box ticked) → keep both groups of columns.
* **Upgrade path:** geocode addresses → coordinates → distance to centre/POI (OSM/Google API); not done yet because it needs an external service.

---

## 8. Integrating the two sources (data integration)

### 8.1 Schema integration
49 columns are shared between the two clean tables; columns that exist in only one source are **left empty** in the other (as required):

* Nhà Tốt only: `usable_area_m2`, `furnishing_status`, 8 characteristic boxes (`alley_car_accessible`, `shape_wide_back`, …).
* Alonhadat only: `has_dining_room`, `has_kitchen`, `has_rooftop`, `has_parking`.

A unique key `listing_uid = source_listing_id` is added (the two sites' ids can collide numerically).

### 8.2 Reconciling representations of the same entity

* **Administrative unit type:** Alonhadat calls every unit "Phường" (ward, e.g. *Phường Củ Chi*), while Nhà Tốt distinguishes *Xã/Phường/Đặc khu* (commune/ward/special zone, e.g. *Xã Củ Chi*). The unit type carries urban ↔ rural information (directly related to land prices). We split out `ward_type` and **look up the unit type from Nhà Tốt** (the source with the official classification) for 98.9 % of Alonhadat listings, changing 34 listings (e.g. Phường → Xã).
* **Spelling:** `Quy Nhơn`/`Qui Nhơn`.

### 8.3 Cross-source deduplication
Two listings are the same house when they match simultaneously on *province + ward + street + price + land area* (5 fields, only for listings with a street name). **101 pairs** → keep the Nhà Tốt version (more structured attributes), drop the Alonhadat version.

### 8.4 "Possibly the same house" groups (`house_group_id`)
After deduplication there are still listings with the same street + area (reposted, different price). We do not delete them but attach **`house_group_id`** (province + ward + street + land area): **19 016 groups; 2 409 groups with ≥ 2 listings (6 532 listings); largest group 21 listings**.
The unit of analysis in the table is *a listing*, not a house. If train/test were split randomly by listing, a house present in both sets would make the evaluation score **artificially high** → at modelling time use `GroupKFold`/`GroupShuffleSplit` with `groups = house_group_id`.

### 8.5 Statistical outliers → flags
`outlier_price_per_m2` (log₁₀ price/m² outside Q1−3·IQR … Q3+3·IQR, **computed per province**, provinces with < 200 listings pooled into "Other": **118 listings**) and `outlier_land_area` (**71 listings**). Not deleted.

---

## 9. Post-integration quality checks (EDA in service of cleaning)

### 9.1 Are empty cells truly missing or not applicable? (missing rate by source × house type)

![Missing rate by source, house type and field](figures/fig_missing_heatmap.png)

| Finding | Interpretation | Action |
|---|---|---|
| `usable_area_m2`, `furnishing_status`: 100 % empty on Alonhadat | **The source does not have the field** (not an error) | Left empty by design |
| `direction` is 70–83 % missing in **both** sources | Posters usually skip it | Not used as a main feature without special handling |
| Legal status missing: Alonhadat street-front houses 26 % vs alley houses 11 %; Nhà Tốt 26–34 % | **Differs by listing type** → not completely at random | Keep empty; add a missing indicator column at modelling time |
| Floors missing 5 % (Alonhadat) vs 28–30 % (Nhà Tốt); toilets missing 71–78 % (Alonhadat, from description only) vs 19–33 % (Nhà Tốt) | The two sources are **not directly comparable** on these fields | Fill from the description with tracing; look at each source separately in analysis |

### 9.2 Are the two sources' prices per m² compatible?

![Price/m² by source within the same province and house type](figures/fig_ppm2_by_source.png)

| Level of comparison | Alonhadat / Nhà Tốt (median price/m²) |
|---|---:|
| Pooled | **1.41×** |
| Same *province × house type* (weighted average) | **1.46×** (street-front houses 1.4–1.9×; alley houses 1.1–1.2×) |
| Same *ward × house type* (115 cells, each source ≥ 5 listings) | **1.15×** (median of cells 1.08×) |

Example for the same type, street-front houses, median price/m²: Ho Chi Minh City 184 vs 110 million; Hà Nội 409 vs 230; Đà Nẵng 117 vs 84. Median land area: Alonhadat 82 m², Nhà Tốt 62 m².

**Key finding.** The initial hypothesis "the gap is because Alonhadat has more street-front houses" is **rejected** (the gap is still 1.46× within the same house type). The gap only shrinks when we control down to the ward level → it is mostly because **Alonhadat concentrates on more expensive wards**, not because the two sites price differently. *Consequence:* fine-grained location (ward/street) is the key variable; `source` should be tried but is not the main cause.

### 9.3 Are the two tails of the price/m² distribution real?
Sample of the 8 highest and 8 lowest listings (`qc/D2_ppm2_tails_sample.csv`):
* High tail: street-front houses on Phan Chu Trinh, Nguyễn Huệ, Pasteur, Tây Hồ… at 1.5–2 billion/m² → **real**; kept and flagged.
* Low tail: garden houses / large plots in the outskirts (1–1.3 million/m²) → real but belonging to the "garden house" group; flagged, EDA decides.

### 9.4 Empty cells are not zeros
See section 5.6.

### 9.5 Duplicates
See sections 8.3–8.4.

---

## 10. Final data table

`data/processed/housing_merged.csv` — **23 139 rows × 68 columns**; full dictionary (description, type, % missing by source): `data/processed/data_dictionary.csv`.

| Group | Columns |
|---|---|
| Identifiers & tracing | `listing_uid`, `source`, `listing_id`, `url`, `posted_date`, `title`, `description`, `price_raw`, `filled_from_text`, `house_group_id` |
| **Target** | `price_vnd` (integer, VND); `price_per_m2_vnd` (derived from the target) |
| Numeric | `land_area_m2`, `usable_area_m2`*, `width_m`, `length_m`, `num_floors`, `num_bedrooms`, `num_toilets`, `road_width_m`, `rental_income_vnd_month` |
| Categorical (Vietnamese) | `property_type`, `direction`, `legal_status`, `legal_level` (0–3), `furnishing_status`* |
| Location (new address) | `province`, `ward_type`, `ward`, `street`, + `district_old` (old district) |
| Alonhadat tick boxes* | `has_dining_room`, `has_kitchen`, `has_rooftop`, `has_parking` (1 / empty) |
| Nhà Tốt characteristic boxes* | `alley_car_accessible`, `shape_wide_back`, `shape_narrow_back`, `planning_affected`, `no_completion_permit`, `dilapidated`, `land_not_converted`, `other_condition` (1 / empty) |
| Flags from descriptions | 23 `txt_*` columns (0/1, both sources) |
| Quality flags | `outlier_price_per_m2`, `outlier_land_area` |

\* present in one source only → empty in the other.

**Data types.** Integer columns are written without `.0` (CSV: `price_vnd = 75000000000`, `num_floors = 6`); decimal columns use a compact format (`52.5`, not `100.0`). When read back with pandas, integer columns with empty cells become `float64`; use `pd.read_csv(..., dtype_backend="numpy_nullable")` or `df.convert_dtypes()` to keep `Int64`.

**Size and distribution:** median price 5.85 billion; mean 9.3 billion; maximum 630 billion. Ho Chi Minh City 72.4 %, Hà Nội 9.0 %, Đà Nẵng 6.7 %. Nhà Tốt 91.6 %.

---

## 11. Limitations and risks

1. **Asking price ≠ transaction price**; there is a tendency to "ask high, negotiate down" (see `txt_negotiable`).
2. **Geographic and source skew**: 72 % Ho Chi Minh City; Alonhadat is small and concentrated in expensive locations. Model results for small provinces will be less reliable.
3. **Structural missingness**, not at random (see 9.1): do not blindly impute means.
4. **Short time span** (≈ 2 months): price trends over time cannot be assessed. Note: Nhà Tốt's `posted_date` is the *latest refresh* (19.5 % of listings refreshed > 7 days after the first post); the time check (notebook 05, Q9b) shows no price drift and adding a date variable does not help → time is not included in the model (D53).
5. **Rule-based** extraction from descriptions has errors; real distances are not measured.
6. **Label leakage** to avoid: `price_per_m2_vnd`, `price_raw`, `outlier_price_per_m2` are computed from or contain the price → **must not be used as features** (full list: `decision_log.md` section 4). `rental_income_vnd_month` taken from descriptions is legitimate but sparse (≈ 10 %).
7. **One house, many listings**: splitting by `house_group_id` is mandatory.

---

## 12. Recommendations for the EDA and modelling steps (drawn from the findings above)

1. **Target variable:** predict `log(price_vnd)` (skew 15 → 0.3); report errors in %, e.g. median APE, and by province / house type group.
2. **Data split:** `GroupKFold` by `house_group_id`; additionally check a split by time (`posted_date`) even though the span is short.
3. **Location:** prioritise `province`, `ward`, `street`; use target encoding **inside the CV loop** to avoid leakage; try `district_old` as an intermediate level.
4. **Missing values:** add missing indicator columns for `direction`, `legal_status`, `road_width_m`…; for tick boxes, convert 1/empty → 0 only at the modelling step and document it.
5. **Check `source`:** try with/without `source`; train separately per source to see the gap (section 9.2).
6. **Outliers:** compare models with/without the `outlier_*` listings; re-examine the two tails per province.
7. **EDA should go on to answer:** (a) price/m² by ward (with listing counts) within the same house type; (b) the relationship price – area – floors; (c) whether `txt_*` flags still carry signal after controlling for floors/area (especially rooftop, elevator); (d) the effect of "currently rented" on price.

---

## 13. Reproduction

Run in order (Python ≥ 3.9; `pandas`, `numpy`, `matplotlib`, `scikit-learn` for one check cell):

| Order | Notebook | Output |
|---|---|---|
| 1 | `01_clean_alonhadat.ipynb` | → `alonhadat_clean.csv`, `alonhadat_cleaning_log.csv` |
| 2 | `02_clean_nhatot.ipynb` | → `nhatot_clean.csv`, `nhatot_cleaning_log.csv` |
| 3 | `03_merge.ipynb` | → `housing_merged.csv`, `data_dictionary.csv`, `merge_log.csv` |
| 4 | `04_quality_checks.ipynb` | → `data/processed/qc/*.csv`, `docs/figures/*.png` |

Each notebook reloads `src/clean/*` itself (`importlib.reload`) so the kernel does not keep an old module version. **If you see English values or `.0`, restart the kernel and rerun in the order above** (the files on disk are already the correct version).

---

## Appendix A. Log of decisions changed during the work

| Decision | First version | Changed to | Reason (finding) |
|---|---|---|---|
| Categorical values | Translated to English | Kept in Vietnamese as in the source | Requirement to keep values unchanged; only column names change |
| Unticked boxes | 0 | **Empty** | 7–18 % of unticked listings still mention the amenity (section 5.6) |
| Rental filter | Remove every title containing "cho thuê" without "bán" (wrongly removed 10 sale listings) | Only remove titles that **start with** "cho thuê" or contain "sang nhượng" | Sale listings saying "đang cho thuê 20tr/tháng" are useful information |
| Flags from descriptions | 32 flags | **23 flags** | 9 flags have no price signal (|t| < 4); R² 0.561 → 0.560 |
| Explanation of the price gap between sources | "Due to the mix of house types" | "Due to Alonhadat concentrating on more expensive wards" | Check: still 1.46× within the same house type; only 1.15× within the same ward × house type |
| Numeric types | `float` (`6.0`) | Integers (`Int64`, CSV without `.0`) for integer columns | Requirement; the data is integer by nature |
| Keeping raw data | Drop `price_string` | Keep as `price_raw` | Trace the original price |

## Appendix B. Likely questions and short answers

* **Why not fill empty cells with 0 or the mean?** Because empty cells here mean *undeclared* (sections 5.6, 9.1); filling with 0 or the mean would create false information and bias the model.
* **Why drop apartments, land and offices?** Different attributes and pricing mechanisms (section 5.5); the target is house prices.
* **Why not delete price/m² outliers?** Statistical outliers may be real street-front houses (section 9.3); only clear errors are deleted (section 5.2, each case checked).
* **Can the two sources be merged?** Yes, after reconciling the representation of administrative units and deduplicating; the price gap is mostly due to location (section 9.2).
* **Does the model leak?** There is a risk if `price_per_m2_vnd`/`price_raw` are used as features, or if train/test is split by listing instead of by `house_group_id` (sections 11–12).
