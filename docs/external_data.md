# External data and old / new addresses

The final pipeline uses two external sources, both from Hugging Face (downloaded by `src/external/download_hf.py` into
`data/external/hf/`, not on Git because of size):

| Source | What the final pipeline uses it for | Code → artifact in the repository | Licence |
|---|---|---|---|
| **`tinixai/vietnam-real-estates`** (house listings, posted 01/06/2025 - 30/03/2026) | external price prior (19 columns) and the transfer model (2 columns) | `src/model/tables/external_prices.py` → `data/processed/ext_prior*.csv`; `src/model/tables/external_model.py` → `ext_model*.csv`, `ext_model_meta.json`, booster `ext_model.txt.gz` (SHA-256: `ext_model_artifacts.sha256`) | CC BY-NC 4.0 (non-commercial, attribution) |
| **`QuangHoDev/removed_outliers_data`, `QuangHoDev/go-vap-data`** (Hồ Chí Minh City listings with coordinates) | external street centroids, one source of the coordinates built from the address | `src/model/tables/external_coords.py` → `data/external/street_coords_ext.csv` (622 street centroids from 16,380 listings, column `n`); the script also writes `ext_listings_coords.csv`, not read by the final pipeline and kept only to validate the manifests of the stored dev runs | no licence declared |

External listings are **features of our listings, never training rows**: they come from another site, are older than
ours, have no description and use old addresses. Their prices are **used as listed**.

## 1. The tinixai listings

`external_prices.load_external` reads the downloaded shards and keeps listings that have a posting date, drops
re-posts (same province, district, ward, street, price, area and floors; the first posting is kept) and applies the
thresholds of our own cleaning (price ≥ 100 million VND, area 10-5,000 m², price/m² 1 million - 2 billion VND). The
**1,203,680** listings that remain are counted in `data/processed/ext_prior_district.csv` (sum of `ext_d_n`) and in
`data/processed/qc/ext_overlap_summary.csv` (posting dates 2025-06-01 to 2026-03-30).

- **External price prior** (19 columns, `external_prices.py`): median, count, Q25 and Q75 of log(price/m²) over all
  external listings of the district and of the street (8); median log area, floors, frontage and road width of the
  street's external listings (4); median and count by street-front / alley position, read from the listing title, at
  district and street level (4); the street median shrunk towards the district median (m = 5), the same for the
  position, and the street's premium over its district (3). 14,797 streets and 554 districts (`ext_prior_street.csv`,
  `ext_prior_district.csv`).
- **Transfer model:** LightGBM trained on the external listings alone (log price/m² from area, floors, bedrooms,
  bathrooms, frontage, road width, street-front flag, province and out-of-fold district / street encodings of the
  external data and the street count; feature list in `ext_model_meta.json`). A random 5% of the external listings is
  set aside before any encoding to choose the number of trees by early stopping; the model is then refitted on all
  external listings with that number of trees. Applied to our listings with encoding tables of all external listings,
  it gives `ext_model_z` and `ext_model_price_log`. The booster is a fixed file.
- **Overlap with our listings:** `src/model_check/ext_overlap.py` → `qc/ext_overlap_summary.csv`: 11.4% of our listings
  (2,996 / 26,282) have an external listing on the same street with the same price and an area within 2%, against
  7.3-7.5% when the area is shifted by ±10% and 1.7-2.1% when the price is shifted by ±10% (placebos). The excess depends
  on the shift, so it does not estimate the share of houses that really appear in both sources. Results
  are reported separately for the listings without a match (`docs/model_results.md`, section 7).

## 2. Old and new addresses

**Background.** Resolution 202/2025/QH15 merged 63 provinces into **34** (effective 12/06/2025) and abolished the
district level from 01/07/2025; wards were merged (several old wards → one new ward; a few old wards were split).
Earlier, on 01/01/2021, Quận 2, Quận 9 and Quận Thủ Đức (Hồ Chí Minh City) became Thành phố Thủ Đức.

| Data | Province | District | Ward |
|---|---|---|---|
| Our crawled data | **new** (34) | **old** (`district_old`, e.g. "Quận Tân Bình") | **new** |
| tinixai (also after 07/2025) | **old** (63) | old | old |

**Shared spatial key** (`src/external/address.py::spatial_key`):

```
spatial_key = NEW PROVINCE | normalised OLD DISTRICT
```

- **Province:** old → new is a deterministic function (each old province belongs to exactly one new province), applied
  with the 63 → 34 table `NEW_TO_OLD`.
- **District:** district names did not change in the data (our crawl keeps the old district), so only text
  normalisation is needed: prefixes (Quận / Huyện / Thị xã / Thành phố / Q. / H. / TP.) dropped, diacritics removed for
  matching, "Quận 12" / "12" / "Q.12" → `12`. Within Hồ Chí Minh City, `2`, `9` and `thu duc` → `thu duc` (the 2021
  merger).
- **Ward:** **not used across the two sources**: there is no official machine-readable old → new ward table, and a guess
  would place listings in the wrong area. Wards are used only within our own data.
- **Street:** the normalised street name within the district key (`external_prices.street_key`).

Rejected alternatives: converting everything to the new address (needs the missing ward table), converting everything
to the old address (our data has only new wards) and using the province only (too coarse: location explains about 70%
of the out-of-sample variance of log price/m² in our data, mostly below the province level; notebook 05, Q3).

**Demo.** The form asks for the province, the old district, the new ward and the street, so the same key is built from
what the user types (`src/model/predictor.py`).
