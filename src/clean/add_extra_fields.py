"""Attach the extra fields to the cleaned tables with ONE schema for both sources: coordinates + who posted the ad.

New columns (all sources; blank where unknown):
    latitude, longitude   WGS84, 6 decimals
    geo_source            'Nhà Tốt (API)'  | 'OpenStreetMap (geocode đường + quận)' | blank
    geo_quality           'api'            Nhà Tốt coordinates returned by the listing API (OSM-geocoded by the site)
                          'street_verified'      Alonhadat geocode within 2 km of the median Nhà Tốt point on the same
                                                 street + district (>= 3 Nhà Tốt listings)
                          'district_plausible'   no Nhà Tốt point on that street; within 10 km of the median Nhà Tốt point
                                                 of the district (>= 10 listings)
                          blank                  no coordinates (rejected or not found)
    osm_id                OpenStreetMap object id given by Nhà Tốt (`location_id`), blank when absent

Who posted the ad (blank = unknown, NOT 0, except where stated):
    is_company_ad         Nhà Tốt only. 1 = the API flags the ad as posted by a business account (broker/agency);
                          0 = the flag is absent in the second crawl (sample of 100 ads: True 78, absent 22, never False,
                          so absent is read as "not flagged"); blank = ad not seen again in the second crawl
    is_owner_listing      Alonhadat only. 1 = the ad carries the 'chính chủ' mark (the contact number is the owner's, as the team reads it;
                          14 of 2,149 raw ads); blank otherwise (rarely set: an unmarked ad is not proof of a broker)
    poster_is_business    harmonised: 1 = Nhà Tốt business ad; 0 = Nhà Tốt not flagged OR Alonhadat ticked 'chính chủ';
                          blank = unknown (all other Alonhadat ads)

Inputs : data/raw/alonhadat_raw.csv (chinh_chu), data/raw/nhatot_raw.csv (with geo columns, see src/collect/merge_geo_into_raw.py),
         data/external/alonhadat_geocode_osm.csv
         data/processed/{nhatot_clean,alonhadat_clean,housing_merged}.csv
Outputs: the same three processed CSVs rewritten with the new columns, data_dictionary.csv updated,
         qc/geo_coverage.csv, qc/geo_alonhadat_check.csv.   Idempotent. Run AFTER notebook 03:
         python src/clean/add_extra_fields.py
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "clean"))
from common import save_csv  # noqa: E402

PROC = os.path.join(ROOT, "data", "processed")
QC = os.path.join(PROC, "qc")
GEO_COLS = ["latitude", "longitude", "geo_source", "geo_quality", "osm_id"]
POSTER_COLS = ["is_company_ad", "is_owner_listing", "poster_is_business"]
ALL_NEW = GEO_COLS + POSTER_COLS
SRC_NT, SRC_OSM = "Nhà Tốt (API)", "OpenStreetMap (geocode đường + quận)"
STREET_KM, DISTRICT_KM = 2.0, 10.0


def haversine_km(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


def in_vietnam(lat, lon):
    return lat.between(8.0, 24.0) & lon.between(102.0, 110.0)


def load_nhatot_geo():
    g = pd.read_csv(os.path.join(ROOT, "data", "raw", "nhatot_raw.csv"),
                    usecols=["list_id", "latitude", "longitude", "location", "location_id"], low_memory=False)
    ll = g["location"].astype("string").str.extract(r"^\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*$").astype(float)
    lat = ll[0].where(ll[0].notna(), pd.to_numeric(g["latitude"], errors="coerce"))   # `location` has more decimals
    lon = ll[1].where(ll[1].notna(), pd.to_numeric(g["longitude"], errors="coerce"))
    ok = in_vietnam(lat, lon)
    out = pd.DataFrame({"listing_id": g["list_id"].astype(str), "latitude": lat.where(ok).round(6),
                        "longitude": lon.where(ok).round(6),
                        "osm_id": g["location_id"].astype("string").str.replace(r"^osm:", "", regex=True)})
    out = out.drop_duplicates("listing_id")
    out["geo_source"] = np.where(out.latitude.notna(), SRC_NT, "")
    out["geo_quality"] = np.where(out.latitude.notna(), "api", "")
    return out


def main():
    nt = pd.read_csv(os.path.join(PROC, "nhatot_clean.csv"), low_memory=False)
    al = pd.read_csv(os.path.join(PROC, "alonhadat_clean.csv"), low_memory=False)
    mg = pd.read_csv(os.path.join(PROC, "housing_merged.csv"), low_memory=False)
    for d in (nt, al, mg):
        d.drop(columns=[c for c in ALL_NEW if c in d.columns], inplace=True)

    # ---- Nhà Tốt: coordinates straight from the API
    geo = load_nhatot_geo()
    nt["_k"] = nt.listing_id.astype(str)
    nt = nt.merge(geo.rename(columns={"listing_id": "_k"}), on="_k", how="left").drop(columns="_k")
    for c in ("geo_source", "geo_quality"):
        nt[c] = nt[c].fillna("")
    rawnt = pd.read_csv(os.path.join(ROOT, "data", "raw", "nhatot_raw.csv"), usecols=["list_id", "ward", "company_ad"], dtype=str, keep_default_na=False, encoding="utf-8-sig")
    rawnt = rawnt.drop_duplicates("list_id").rename(columns={"list_id": "_k", "ward": "_seen"})
    nt["_k"] = nt.listing_id.astype(str)
    nt = nt.merge(rawnt, on="_k", how="left")
    seen = nt["_seen"].fillna("") != ""
    nt["is_company_ad"] = pd.Series(np.where(seen, (nt.company_ad.fillna("").str.lower() == "true").astype(int), -1), index=nt.index).replace(-1, pd.NA).astype("Int64")
    nt["is_owner_listing"] = pd.array([pd.NA] * len(nt), dtype="Int64")
    nt["poster_is_business"] = nt["is_company_ad"]
    nt = nt.drop(columns=["_k", "_seen", "company_ad"])
    print(f"Nhà Tốt: {len(nt):,} listings; with coordinates {nt.latitude.notna().sum():,} "
          f"({nt.latitude.notna().mean():.1%}); with osm_id {nt.osm_id.notna().sum():,}")

    # ---- Alonhadat: OpenStreetMap geocode, then verified against Nhà Tốt points
    gc = pd.read_csv(os.path.join(ROOT, "data", "external", "alonhadat_geocode_osm.csv"), low_memory=False)
    gc["g_lat"] = pd.to_numeric(gc.lat, errors="coerce"); gc["g_lon"] = pd.to_numeric(gc.lon, errors="coerce")
    gc = gc[["street", "district_old", "province", "g_lat", "g_lon", "osm_class", "osm_kind"]]
    al = al.merge(gc, on=["street", "district_old", "province"], how="left")
    ok = in_vietnam(al.g_lat, al.g_lon)
    al["g_lat"], al["g_lon"] = al.g_lat.where(ok), al.g_lon.where(ok)
    ref = nt.dropna(subset=["latitude"])
    st = ref.groupby(["province", "district_old", "street"]).latitude.agg(["median", "size"]).rename(columns={"median": "s_lat", "size": "s_n"})
    st["s_lon"] = ref.groupby(["province", "district_old", "street"]).longitude.median()
    di = ref.groupby(["province", "district_old"]).latitude.agg(["median", "size"]).rename(columns={"median": "d_lat", "size": "d_n"})
    di["d_lon"] = ref.groupby(["province", "district_old"]).longitude.median()
    al = al.merge(st.reset_index(), on=["province", "district_old", "street"], how="left").merge(di.reset_index(), on=["province", "district_old"], how="left")
    al["d_street_km"] = np.where((al.s_n >= 3) & al.g_lat.notna(), haversine_km(al.g_lat, al.g_lon, al.s_lat, al.s_lon), np.nan)
    al["d_district_km"] = np.where((al.d_n >= 10) & al.g_lat.notna(), haversine_km(al.g_lat, al.g_lon, al.d_lat, al.d_lon), np.nan)
    q = np.where(al.d_street_km <= STREET_KM, "street_verified",
        np.where(al.d_street_km.isna() & (al.d_district_km <= DISTRICT_KM), "district_plausible", ""))
    al["geo_quality"] = q
    keep = al.geo_quality != ""
    al["latitude"] = al.g_lat.where(keep).round(6); al["longitude"] = al.g_lon.where(keep).round(6)
    al["geo_source"] = np.where(keep, SRC_OSM, ""); al["osm_id"] = pd.NA
    chk = al[["listing_id", "street", "district_old", "province", "g_lat", "g_lon", "osm_class", "osm_kind", "s_n", "d_street_km", "d_district_km", "geo_quality"]]
    chk.to_csv(os.path.join(QC, "geo_alonhadat_check.csv"), index=False, encoding="utf-8-sig")
    al = al.drop(columns=[c for c in al.columns if c.startswith(("g_", "s_", "d_")) or c in ("osm_class", "osm_kind")])
    n_found = chk.g_lat.notna().sum()
    print(f"Alonhadat: {len(al):,} listings; geocoded {n_found:,}; kept {keep.sum():,} "
          f"(street_verified {(chk.geo_quality=='street_verified').sum():,}, district_plausible {(chk.geo_quality=='district_plausible').sum():,}); "
          f"rejected/not found {len(al)-keep.sum():,}")
    v = chk.d_street_km.dropna()
    if len(v):
        print(f"  distance to Nhà Tốt street median (km): median {v.median():.2f}, p75 {v.quantile(.75):.2f}, p90 {v.quantile(.9):.2f}, share<=2km {(v<=STREET_KM).mean():.1%} (n={len(v)})")

    rawal = pd.read_csv(os.path.join(ROOT, "data", "raw", "alonhadat_raw.csv"), usecols=["ma_tin", "chinh_chu"], dtype=str, keep_default_na=False, encoding="utf-8-sig")
    rawal = rawal.drop_duplicates("ma_tin").rename(columns={"ma_tin": "_k"})
    al["_k"] = al.listing_id.astype(str)
    al = al.merge(rawal, on="_k", how="left")
    al["is_owner_listing"] = pd.Series(np.where(al.chinh_chu.fillna("") == "check", 1, -1), index=al.index).replace(-1, pd.NA).astype("Int64")
    al["is_company_ad"] = pd.array([pd.NA] * len(al), dtype="Int64")
    al["poster_is_business"] = pd.Series(np.where(al.is_owner_listing.fillna(0).astype(int) == 1, 0, -1), index=al.index).replace(-1, pd.NA).astype("Int64")
    al = al.drop(columns=["_k", "chinh_chu"])
    print(f"Alonhadat 'chính chủ' ticked: {int(al.is_owner_listing.fillna(0).sum())} of {len(al):,} cleaned ads")

    # ---- merged table: same columns for every row
    pick = ALL_NEW
    nt["_s"], al["_s"] = nt["source"], al["source"]
    both = pd.concat([nt[["_s", "listing_id"] + pick], al[["_s", "listing_id"] + pick]], ignore_index=True)
    both["listing_id"] = both.listing_id.astype(str)
    mg["_k"] = mg.listing_id.astype(str)
    mg = mg.merge(both.rename(columns={"_s": "source", "listing_id": "_k"}), on=["source", "_k"], how="left").drop(columns="_k")
    for c in ("geo_source", "geo_quality"):
        mg[c] = mg[c].fillna("")
    for d in (nt, al):
        d.drop(columns="_s", inplace=True)
    for d, name in ((nt, "nhatot_clean.csv"), (al, "alonhadat_clean.csv"), (mg, "housing_merged.csv")):
        save_csv(d, os.path.join(PROC, name))

    cov = (mg.assign(has_geo=mg.latitude.notna()).groupby("source")
             .agg(rows=("has_geo", "size"), with_coordinates=("has_geo", "sum")).reset_index())
    cov["share"] = (cov.with_coordinates / cov.rows).round(4)
    qual = mg.groupby(["source", "geo_quality"]).size().rename("rows").reset_index()
    cov.to_csv(os.path.join(QC, "geo_coverage.csv"), index=False, encoding="utf-8-sig")
    qual.to_csv(os.path.join(QC, "geo_quality_counts.csv"), index=False, encoding="utf-8-sig")
    print(cov.to_string(index=False)); print(qual.to_string(index=False))

    # ---- data dictionary
    dd_path = os.path.join(PROC, "data_dictionary.csv")
    dd = pd.read_csv(dd_path, encoding="utf-8-sig")
    dd = dd[~dd["column"].isin(ALL_NEW)]
    desc = {"latitude": "Vĩ độ (WGS84). Nhà Tốt: từ API tin đăng; Alonhadat: geocode OpenStreetMap theo đường + quận, đã kiểm chứng với tọa độ Nhà Tốt; trống nếu không có",
            "longitude": "Kinh độ (WGS84), cùng nguồn với latitude",
            "geo_source": "Nguồn của tọa độ: 'Nhà Tốt (API)' hoặc 'OpenStreetMap (geocode đường + quận)'; trống nếu không có",
            "geo_quality": "Độ tin cậy tọa độ: api | street_verified (cách điểm Nhà Tốt cùng đường ≤ 2 km) | district_plausible (≤ 10 km so với trung vị quận); trống nếu không có",
            "osm_id": "Mã đối tượng OpenStreetMap mà Nhà Tốt gán cho tin (location_id); trống khi không có và với Alonhadat",
            "is_company_ad": "Chỉ Nhà Tốt. 1 = API đánh dấu tin của tài khoản doanh nghiệp/môi giới; 0 = API không đánh dấu (suy ra không phải); trống = tin không còn trong lần crawl thứ hai hoặc Alonhadat",
            "is_owner_listing": "Chỉ Alonhadat. 1 = tin có đánh dấu 'chính chủ' (số điện thoại là của chủ nhà); rất hiếm (14/2 149 tin thô); trống nếu không đánh dấu (không chắc là môi giới)",
            "poster_is_business": "Gộp hai nguồn: 1 = tin doanh nghiệp/môi giới (Nhà Tốt); 0 = Nhà Tốt không đánh dấu hoặc Alonhadat tích chính chủ; trống = chưa biết"}
    dt = {"latitude": "float64", "longitude": "float64", "geo_source": "object", "geo_quality": "object", "osm_id": "object", "is_company_ad": "Int64", "is_owner_listing": "Int64", "poster_is_business": "Int64"}
    rows = []
    for c in ALL_NEW:
        r = {"column": c, "dtype": dt[c], "description": desc[c], "n_unique": int(mg[c].replace("", np.nan).nunique())}
        for src, key in (("alonhadat", "pct_missing_alonhadat"), ("nhatot", "pct_missing_nhatot")):
            s = mg[mg.source == src][c]
            r[key] = round(float((s.isna() | (s.astype(str) == "")).mean() * 100), 1)
        rows.append(r)
    for c in dd.columns:
        for r in rows:
            r.setdefault(c, "")
    dd = pd.concat([dd, pd.DataFrame(rows)[dd.columns]], ignore_index=True)
    dd.to_csv(dd_path, index=False, encoding="utf-8-sig")
    print("data_dictionary rows:", len(dd), "| merged columns:", mg.shape[1])


if __name__ == "__main__":
    main()
