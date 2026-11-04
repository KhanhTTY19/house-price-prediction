"""Put Chợ Tốt and Alonhadat ads into one schema. The output holds Chợ Tốt data, so never publish it.

Province and district use the pre-2025 administrative names, which both sources can provide.
Usage: python merge_sources.py
"""
import json
import os
import re
import unicodedata

import numpy as np
import pandas as pd

from pilot_analysis import district_of, to_float

OUT = "data/chotot_alonhadat_merged.csv"
SUMMARY_OUT = "data/chotot_alonhadat_price_by_province.csv"
CHOTOT_FILES = ["data/chotot_ads.csv", "data/chotot_ads_v2.csv"]
ALONHADAT_FILES = ["data/alonhadat_pilot.csv", "data/alonhadat_list.csv"]
DETAIL_FILE = "data/alonhadat_detail.csv"
# Labels read from the API's own `params` field. Legal and house-type codes have no published labels.
CHOTOT_DIRECTION = {1: "Đông", 2: "Tây", 3: "Nam", 4: "Bắc", 5: "Đông Bắc", 6: "Đông Nam", 7: "Tây Bắc", 8: "Tây Nam"}
COLUMNS = [
    "listing_id", "source", "url", "title", "description", "date_posted", "price_vnd", "area_m2",
    "bedrooms", "floors", "direction", "ward", "district", "province", "toilets", "width_m", "length_m",
    "street_width_m", "parking", "house_type_code", "legal_code", "legal_text", "property_type_text",
    "has_detail", "property_key",
]


def clean_name(text):
    if pd.isna(text):
        return np.nan
    text = unicodedata.normalize("NFC", str(text)).strip()
    text = re.sub(r"^(?:Tp\.?|TP\.?|Thành phố|Tỉnh)\s+", "", text)
    text = re.sub(r"\s+", " ", text)
    return {"Bà Rịa Vũng Tàu": "Bà Rịa - Vũng Tàu", "Huế": "Thừa Thiên Huế"}.get(text, text)


def last_part(address):
    return str(address).rsplit(",", 1)[-1].strip()


def read_all(paths):
    """Concatenate crawl files, keeping the newest copy of each listing."""
    frames = [pd.read_csv(path, dtype={"listing_id": str}) for path in paths if os.path.exists(path)]
    return pd.concat(frames, ignore_index=True).drop_duplicates("listing_id", keep="last")


def from_chotot():
    raw = read_all(CHOTOT_FILES)
    return pd.DataFrame({
        "listing_id": raw["listing_id"], "source": "chotot", "url": raw["url"], "title": raw["title"],
        "description": raw["description_brief"], "date_posted": raw["date_posted"],
        "price_vnd": raw["price_vnd"], "area_m2": raw["area_m2"], "bedrooms": raw["bedrooms"],
        "floors": raw["floors"], "direction": raw["direction"].map(CHOTOT_DIRECTION), "ward": raw["ward"],
        "district": raw["old_address"].map(lambda a: str(a).split(", ")[-2] if str(a).count(", ") >= 1 else np.nan),
        "province": raw["province"], "toilets": raw["toilets"], "width_m": raw["width"], "length_m": raw["length"],
        "street_width_m": np.nan, "parking": np.nan,
        "house_type_code": raw["house_type"], "legal_code": raw["legal_document"],
        "legal_text": np.nan, "property_type_text": np.nan, "has_detail": 1,
    })


def alonhadat_details():
    """Detail-page fields keyed by listing id; empty when no detail run exists yet."""
    if not os.path.exists(DETAIL_FILE):
        return pd.DataFrame(columns=["listing_id"])
    detail = pd.read_csv(DETAIL_FILE, dtype={"listing_id": str})
    detail = detail[detail["http_status"] == 200].drop_duplicates("listing_id", keep="last")
    attributes = pd.DataFrame([json.loads(text) if isinstance(text, str) else {} for text in detail["attributes_json"]])
    attributes.index = detail.index
    wanted = {"phap_ly": "legal_text", "loai_bds": "property_type_text", "chieu_ngang": "width_text",
              "chieu_dai": "length_text", "so_lau": "floors_detail", "so_phong_ngu": "bedrooms_detail"}
    out = attributes.reindex(columns=list(wanted)).rename(columns=wanted)
    out["listing_id"] = detail["listing_id"]
    out["description_full"] = detail["description_full"]
    return out


def from_alonhadat():
    raw = read_all(ALONHADAT_FILES)
    raw = raw.merge(alonhadat_details(), on="listing_id", how="left")
    for column in ["description_full", "legal_text", "property_type_text", "width_text", "length_text",
                   "floors_detail", "bedrooms_detail"]:
        if column not in raw:
            raw[column] = np.nan
    has_full_text = raw["description_full"].fillna("").str.len() > 0
    return pd.DataFrame({
        "listing_id": raw["listing_id"], "source": "alonhadat", "url": raw["url"], "title": raw["title"],
        "description": raw["description_full"].where(has_full_text, raw["description_brief"]),
        "date_posted": raw["date_posted"],
        "price_vnd": pd.to_numeric(raw["price_vnd"], errors="coerce"),
        "area_m2": pd.to_numeric(raw["area_m2"], errors="coerce"),
        "bedrooms": raw["bedrooms"].fillna(pd.to_numeric(raw["bedrooms_detail"], errors="coerce")),
        "floors": raw["floors"].map(to_float).fillna(raw["floors_detail"].map(to_float)),
        "direction": raw["direction"], "ward": raw["ward"],
        "district": raw["old_address"].map(district_of), "province": raw["old_address"].map(last_part),
        "toilets": np.nan, "width_m": raw["width_text"].map(to_float), "length_m": raw["length_text"].map(to_float),
        "street_width_m": raw["street_width_text"].map(to_float), "parking": raw["parking"],
        "house_type_code": np.nan, "legal_code": np.nan,
        "legal_text": raw["legal_text"], "property_type_text": raw["property_type_text"],
        "has_detail": has_full_text.astype(int),
    })


def main():
    merged = pd.concat([from_chotot(), from_alonhadat()], ignore_index=True)
    n_raw = merged["source"].value_counts().to_dict()
    merged["province"] = merged["province"].map(clean_name)
    merged["district"] = merged["district"].map(clean_name)
    merged = merged[(merged["price_vnd"] > 0) & (merged["area_m2"] > 0)].copy()

    # Trim implausible price per m2 inside each source, because the two markets differ.
    per_m2 = merged["price_vnd"] / merged["area_m2"]
    low = per_m2.groupby(merged["source"]).transform(lambda s: s.quantile(0.01))
    high = per_m2.groupby(merged["source"]).transform(lambda s: s.quantile(0.99))
    merged = merged[per_m2.between(low, high)].copy()

    # Same price, area and district is treated as one property, so CV can keep re-posts in one fold.
    merged["property_key"] = (merged["price_vnd"].astype("int64").astype(str) + "|"
                              + merged["area_m2"].round(1).astype(str) + "|" + merged["district"].fillna("?"))
    # One ad per line, so the CSV also reads as a table in a plain text editor.
    for column in ["title", "description"]:
        merged[column] = merged[column].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    merged[COLUMNS].to_csv(OUT, index=False)

    price_bn = merged["price_vnd"] / 1e9
    grouped = merged.assign(price_bn=price_bn, price_per_m2_m=merged["price_vnd"] / merged["area_m2"] / 1e6).groupby("province")
    summary = pd.DataFrame({
        "n_ads": grouped.size(),
        "price_p25_bn": grouped["price_bn"].quantile(0.25),
        "price_median_bn": grouped["price_bn"].median(),
        "price_p75_bn": grouped["price_bn"].quantile(0.75),
        "price_per_m2_median_m": grouped["price_per_m2_m"].median(),
        "area_median_m2": grouped["area_m2"].median(),
    }).round(2).sort_values("n_ads", ascending=False)
    summary.to_csv(SUMMARY_OUT)
    print(summary.head(8).to_string())

    in_both = merged.groupby("property_key")["source"].nunique()
    print("raw", n_raw, "kept", merged["source"].value_counts().to_dict())
    print("rows in re-post groups", int(merged["property_key"].duplicated(keep=False).sum()),
          "| keys seen in both sources", int((in_both > 1).sum()))
    a, c = merged[merged["source"] == "alonhadat"], merged[merged["source"] == "chotot"]
    print("province overlap", len(set(a["province"]) & set(c["province"])), "of", a["province"].nunique(),
          "alonhadat;", c["province"].nunique(), "chotot; alonhadat only:", sorted(set(a["province"]) - set(c["province"])))
    print("district missing", merged.groupby("source")["district"].apply(lambda s: round(s.isna().mean(), 3)).to_dict())
    print("median bn", (merged.groupby("source")["price_vnd"].median() / 1e9).round(2).to_dict())
    print("direction values", merged.groupby("source")["direction"].nunique().to_dict(),
          "missing", merged.groupby("source")["direction"].apply(lambda s: round(s.isna().mean(), 3)).to_dict())
    print("top provinces", merged["province"].value_counts().head(6).to_dict())
    print("sample districts", c["district"].dropna().head(3).tolist(), a["district"].dropna().head(3).tolist())


if __name__ == "__main__":
    main()
