"""Build ONE harmonised table of listings from all external sources + our own crawl.

Output: data/processed/external_listings.parquet  (+ qc/external_build_log.csv)

Unified columns
    source, window, posted_date, province_raw, province_new, district_raw, district_key,
    property_group, frontage_type, price_vnd, area_m2, ppm2_vnd, floors, bedrooms, bathrooms,
    frontage_m, road_width_m

Run:  python src/external/build_external.py
Every rule below is documented in docs/external_data_and_time.md (section 4).
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "external"))
from address import (ascii_key, district_core, province_new, spatial_key,  # noqa: E402
                     split_address_plain, split_address_prefixed)

EXT = os.path.join(ROOT, "data", "external")
HF = os.path.join(EXT, "hf")
OUT = os.path.join(ROOT, "data", "processed")
LOG = []

# same hard thresholds as the main cleaning (decision D-thresholds): price >= 100M VND,
# area in [10, 5000] m2, price per m2 in [1M, 2B] VND
MIN_PRICE, MIN_AREA, MAX_AREA, MIN_PPM2, MAX_PPM2 = 1e8, 10, 5000, 1e6, 2e9


def log(source, step, n_before, n_after, note=""):
    LOG.append(dict(source=source, step=step, rows_before=n_before, rows_after=n_after, note=note))
    print(f"[{source}] {step}: {n_before:,} -> {n_after:,} {note}")


def frontage_type(title):
    """Coarse position-in-street flag from the TITLE (available in every source; Vietnamese values)."""
    t = ascii_key(title)
    if re.search(r"\b(hem|ngo|kiet|ngach|hxh|ngo oto)\b", t):
        return "hẻm/ngõ"
    if re.search(r"\b(mat pho|mat tien|mat duong|mt)\b", t):
        return "mặt phố"
    return np.nan


NON_HOUSE = re.compile(
    r"\b(can ho|chung cu|ban dat|dat nen|dat tho cu|lo dat|dat vuon|dat nong|kho xuong|nha xuong|mat bang|van phong|"
    r"cho thue|sang nhuong|penthouse|condotel|officetel|duplex|studio)\b")


def finish(df, source, window):
    df = df.copy()
    df["source"], df["window"] = source, window
    n0 = len(df)
    df["price_vnd"] = pd.to_numeric(df["price_vnd"], errors="coerce")
    df["area_m2"] = pd.to_numeric(df["area_m2"], errors="coerce")
    df = df[(df.price_vnd >= MIN_PRICE) & df.area_m2.between(MIN_AREA, MAX_AREA)]
    df["ppm2_vnd"] = df.price_vnd / df.area_m2
    df = df[df.ppm2_vnd.between(MIN_PPM2, MAX_PPM2)]
    log(source, "valid price/area/ppm2 thresholds", n0, len(df))
    df["province_new"] = df["province_raw"].map(province_new)
    df["district_key"] = [spatial_key(p, d) for p, d in zip(df["province_raw"], df["district_raw"])]
    cols = ["source", "window", "posted_date", "province_raw", "province_new", "district_raw", "district_key",
            "property_group", "frontage_type", "price_vnd", "area_m2", "ppm2_vnd", "floors", "bedrooms", "bathrooms",
            "frontage_m", "road_width_m"]
    for c in cols:
        if c not in df:
            df[c] = np.nan
    return df[cols]


# --------------------------------------------------------------------------- tinixai
def load_tinixai():
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(HF, "vietnam-real-estates_*.parquet")))],
                  ignore_index=True)
    n0 = len(d)
    d["posted_date"] = pd.to_datetime(d["published_at"], errors="coerce")
    d = d[d.posted_date.notna()]
    log("tinixai", "has publication date", n0, len(d))
    # exact duplicates (same listing re-posted in the dump)
    # re-posts: the same house is re-published many times (43% of rows). Keep the FIRST posting only, because the
    # price index should follow the first asking price and re-posts would over-weight long-lived listings.
    k = ["province_name", "district_name", "ward_name", "street_name", "price", "area", "floor_count", "bedroom_count"]
    n1 = len(d); d = d.sort_values("posted_date").drop_duplicates(k, keep="first")
    log("tinixai", "re-posts removed (keep first posting)", n1, len(d), "key=province,district,ward,street,price,area,floors,bedrooms")
    out = pd.DataFrame({
        "posted_date": d.posted_date, "province_raw": d.province_name, "district_raw": d.district_name,
        "property_group": np.where(d.property_type_name.eq("Nhà"), "Nhà", "Biệt thự/Shophouse"),
        "frontage_type": d["name"].map(frontage_type), "price_vnd": d.price, "area_m2": d.area,
        "floors": d.floor_count, "bedrooms": d.bedroom_count, "bathrooms": d.bathroom_count,
        "frontage_m": d.frontage_width, "road_width_m": d.road_width})
    return finish(out, "tinixai", "tinixai_2025_26")


# --------------------------------------------------------------------------- s1 (text entities)
_NUM = r"(\d+(?:[.,]\d+)?)"
_PRICE_ITEM = re.compile(_NUM + r"\s*(tỷ|tỉ|ty|tr|triệu)\s*(\d+)?", re.I)
_AREA_ITEM = re.compile(_NUM + r"\s*(?:m²|m2|mét vuông)", re.I)
_LIST_ITEM = re.compile(r"'([^']*)'|\"([^\"]*)\"")


def _items(s):
    return [a or b for a, b in _LIST_ITEM.findall(str(s))]


def parse_price_items(s):
    """Entity list like ['6.3 tỷ', '6,3 tỷ'] / ['4ty8'] -> VND (NaN if empty, per-m2, or contradictory)."""
    vals = []
    for it in _items(s):
        low = it.lower()
        if re.search(r"/\s*m|\bm2\b|m²|/th", low):  # per m2 or per month: not a total price
            continue
        m = _PRICE_ITEM.search(low)
        if not m:
            continue
        x = float(m.group(1).replace(",", "."))
        unit = m.group(2)
        if unit in ("tỷ", "tỉ", "ty"):
            v = x * 1e9
            if m.group(3) and re.fullmatch(r"\d+", m.group(1)):  # '4ty8' -> 4.8 ty (integer part only)
                v = (float(m.group(1)) + float("0." + m.group(3))) * 1e9
        else:
            v = x * 1e6
        vals.append(v)
    if not vals:
        return np.nan
    lo, hi = min(vals), max(vals)
    return lo if hi <= lo * 1.05 else np.nan


def parse_area_items(*lists):
    """Entity lists -> one unambiguous land area in m2 (NaN if none or conflicting values)."""
    vals = set()
    for s in lists:
        for it in _items(s):
            for m in _AREA_ITEM.finditer(it):
                vals.add(round(float(m.group(1).replace(",", ".")), 1))
    return vals.pop() if len(vals) == 1 else np.nan


def load_s1():
    d = pd.concat([pd.read_parquet(f, columns=["text", "updated_at", "post_date", "address", "PRI", "CAR", "ARA"])
                   for f in sorted(glob.glob(os.path.join(HF, "s1_*.parquet")))], ignore_index=True)
    n0 = len(d)
    head = d["text"].fillna("").str[:200].map(ascii_key)
    keep = ~head.str.contains(NON_HOUSE)
    d = d[keep]; log("s1", "drop non-house / rental by text head", n0, len(d), "heuristic: no property-type column")
    n1 = len(d)
    # effective posting date: real dd/mm/yyyy if present, 'Hôm nay' -> updated_at, 'Hôm qua' -> updated_at - 1 day
    real = pd.to_datetime(d.post_date, format="%d/%m/%Y", errors="coerce")
    upd = pd.to_datetime(d.updated_at).dt.normalize()
    eff = real.copy()
    eff[d.post_date.eq("Hôm nay")] = upd[d.post_date.eq("Hôm nay")]
    eff[d.post_date.eq("Hôm qua")] = (upd - pd.Timedelta(days=1))[d.post_date.eq("Hôm qua")]
    d["posted_date"] = eff
    d = d[d.posted_date.notna()]; log("s1", "has usable posting date", n1, len(d), "real date or Hôm nay/Hôm qua")
    n2 = len(d)
    d["price_vnd"] = d.PRI.map(parse_price_items)
    d["area_m2"] = [parse_area_items(a, b) for a, b in zip(d.CAR, d.ARA)]
    d = d[d.price_vnd.notna() & d.area_m2.notna()]; log("s1", "unambiguous price AND area from entities", n2, len(d))
    n3 = len(d); d = d.sort_values("posted_date").drop_duplicates(["address", "price_vnd", "area_m2"], keep="first")
    log("s1", "re-posts removed (keep first posting)", n3, len(d), "key=address,price,area")
    addr = d.address.map(split_address_prefixed)
    d["province_raw"] = addr.str[0]; d["district_raw"] = addr.str[1]
    d["frontage_type"] = d["text"].str[:200].map(frontage_type)
    d["property_group"] = "Nhà"
    return finish(d, "s1", "s1_2023_24")


# --------------------------------------------------------------------------- Kaggle 2024 (undated)
def load_kaggle2024():
    d = pd.read_csv(os.path.join(EXT, "vietnam_housing_dataset.csv"))
    a = d.Address.map(split_address_plain)
    out = pd.DataFrame({
        "posted_date": pd.NaT, "province_raw": a.str[0], "district_raw": a.str[1],
        "property_group": "Nhà", "frontage_type": d.Address.map(frontage_type),
        "price_vnd": d.Price * 1e9, "area_m2": d.Area, "floors": d.Floors, "bedrooms": d.Bedrooms,
        "bathrooms": d.Bathrooms, "frontage_m": d.Frontage, "road_width_m": d["Access Road"]})
    return finish(out, "kaggle2024", "kaggle_2024_undated")


# --------------------------------------------------------------------------- crawl_data.csv (HCM 2022-23)
def parse_mixed_price(v):
    """crawl_data 'Price' mixes units: 5.8 (tỷ = billion), 2950 (triệu = million), 680000000 (VND), 'TT' (thỏa thuận = negotiable)."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return np.nan
    if 0.3 <= x <= 500:
        return x * 1e9
    if 500 < x <= 500_000:
        return x * 1e6
    if x >= 1e8:
        return x
    return np.nan


def load_crawl_hcm():
    d = pd.read_csv(os.path.join(EXT, "crawl_data.csv"), engine="python", on_bad_lines="skip")
    n0 = len(d)
    t = d.Title.fillna("").map(ascii_key)
    d = d[~t.str.contains(NON_HOUSE) & ~t.str.contains(r"\b(cua|nhua|go|noi that|son|gach|xay dung|thiet ke)\b")]
    d = d[d.Title.fillna("").str.lower().str.contains(r"nhà|nha\b|hẻm|hxh|mặt tiền|mt|lầu|tầng|trệt|sổ", regex=True)]
    log("crawl_data", "keep house-like titles (file also holds door/service ads)", n0, len(d))
    n1 = len(d); d = d.sort_values("Postdate").drop_duplicates(["Title", "Price", "Area", "District"], keep="first")
    log("crawl_data", "re-posts removed (keep first posting)", n1, len(d), "key=title,price,area,district")
    slug = d.District.fillna("").str.replace("-", " ").map(ascii_key)
    out = pd.DataFrame({
        "posted_date": pd.to_datetime(d.Postdate, errors="coerce"), "province_raw": "Hồ Chí Minh",
        "district_raw": slug, "property_group": "Nhà", "frontage_type": d.Title.map(frontage_type),
        "price_vnd": d.Price.map(parse_mixed_price), "area_m2": d.Area, "bedrooms": d.Bedrooms, "bathrooms": d.WCs})
    return finish(out, "crawl_data", "hcm_crawl_2022_23")


# --------------------------------------------------------------------------- our own crawl
def load_ours():
    m = pd.read_csv(os.path.join(OUT, "housing_merged.csv"), low_memory=False)
    ph = m.property_type.astype(str)
    out = pd.DataFrame({
        "posted_date": pd.to_datetime(m.posted_date, errors="coerce"), "province_raw": m.province,
        "district_raw": m.district_old, "property_group": np.where(ph.str.contains("iệt thự|hophouse"), "Biệt thự/Shophouse", "Nhà"),
        "frontage_type": m.title.map(frontage_type), "price_vnd": m.price_vnd, "area_m2": m.land_area_m2,
        "floors": m.num_floors, "bedrooms": m.num_bedrooms, "bathrooms": m.num_toilets,
        "frontage_m": m.width_m, "road_width_m": m.road_width_m})
    return finish(out, "ours", "ours_2026_11")


if __name__ == "__main__":
    parts = [load_ours(), load_tinixai(), load_s1(), load_kaggle2024(), load_crawl_hcm()]
    allx = pd.concat(parts, ignore_index=True)
    allx["posted_date"] = pd.to_datetime(allx.posted_date).dt.normalize()
    allx["ym"] = allx.posted_date.dt.to_period("M").astype("string")
    os.makedirs(os.path.join(OUT, "qc"), exist_ok=True)
    allx.to_parquet(os.path.join(OUT, "external_listings.parquet"), index=False)
    pd.DataFrame(LOG).to_csv(os.path.join(OUT, "qc", "external_build_log.csv"), index=False, encoding="utf-8-sig")
    print(allx.groupby("window").agg(rows=("price_vnd", "size"), d0=("posted_date", "min"), d1=("posted_date", "max"),
                                     med_ppm2_mil=("ppm2_vnd", lambda s: round(s.median() / 1e6, 1))).to_string())
    ours = set(allx.loc[allx.window == "ours_2026_11", "district_key"].dropna())
    print("district_key match with our crawl:")
    print(allx.groupby("window").district_key.apply(lambda s: round(s.isin(ours).mean(), 3)).to_string())
    print("province_new missing:", allx.groupby("window").province_new.apply(lambda s: round(s.isna().mean(), 4)).to_dict())
