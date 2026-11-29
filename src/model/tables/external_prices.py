#!/usr/bin/env python
"""Location price priors from the external tinixai listings (1.3 M house listings, 06/2025-03/2026).

For every listing of ours, look up the median log(price/m2) of the external listings on the same street
(province|district|street) and in the same district, with counts and spread. The tables are built from
external prices only, never from our own prices, so they are leak-free and can be attached to dev and test rows alike.
External rows are shifted to 03/2026 with the per-city drift slopes before aggregation.

Output: data/processed/ext_prior.csv (listing_uid + ext_* columns), the key-level tables ext_prior_{district,street,
district_front,street_front}.csv used by predictor.py, and a coverage summary on stdout.
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from src.external.address import ascii_key, spatial_key  # noqa: E402
from src.model.data import PROC, ROOT, load  # noqa: E402
from src.model.drift import FALLBACK_SLOPE  # noqa: E402

HF = os.path.join(ROOT, "data", "external", "hf")
OUT = os.path.join(PROC, "ext_prior.csv")
REF = pd.Period("2026-03", "M")
_STREET_PREFIX = re.compile(r"^(duong|pho|dai lo|quoc lo|ql|tinh lo|tl|hem|ngo|ngach|kiet)\s+")


def street_key(s):
    k = ascii_key(s)
    if not k:
        return ""
    k2 = _STREET_PREFIX.sub("", k)
    return k2 or k


def frontage(title):
    t = ascii_key(title)
    if re.search(r"\b(hem|ngo|kiet|ngach|hxh|ngo oto)\b", t):
        return "hem"
    if re.search(r"\b(mat pho|mat tien|mat duong|mt)\b", t):
        return "mt"
    return "na"


def load_external():
    files = sorted(glob.glob(os.path.join(HF, "vietnam-real-estates_*.parquet")))
    cols = ["name", "property_type_name", "province_name", "district_name", "ward_name", "street_name", "price", "area",
            "floor_count", "frontage_width", "road_width", "published_at", "bedroom_count", "bathroom_count"]
    d = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    n0 = len(d)
    d["posted_date"] = pd.to_datetime(d.published_at, errors="coerce")
    d = d[d.posted_date.notna()]
    k = ["province_name", "district_name", "ward_name", "street_name", "price", "area", "floor_count"]
    d = d.sort_values("posted_date").drop_duplicates(k, keep="first")
    d["price"] = pd.to_numeric(d.price, errors="coerce")
    d["area"] = pd.to_numeric(d.area, errors="coerce")
    d = d[(d.price >= 1e8) & d.area.between(10, 5000)]
    d["ppm2"] = d.price / d.area
    d = d[d.ppm2.between(1e6, 2e9)].copy()
    print(f"tinixai rows {n0:,} -> {len(d):,} after dedup / thresholds")
    d["key_d"] = [spatial_key(p, q) for p, q in zip(d.province_name, d.district_name)]
    d = d[d.key_d.notna()].copy()
    d["prov"] = d.key_d.str.split("|").str[0]
    d["key_s"] = np.where(d.street_name.notna(), d.key_d + "|" + d.street_name.map(street_key), None)
    d.loc[d.key_s.notna() & d.key_s.str.endswith("|"), "key_s"] = None
    months = (REF - d.posted_date.dt.to_period("M")).map(lambda x: x.n)
    slope = d.prov.map(FALLBACK_SLOPE).fillna(0.0)
    d["z"] = np.log(d.ppm2) + slope * months          # log ppm2 shifted to 03/2026
    d["front"] = d.name.map(frontage)
    d["log_area"] = np.log(d.area)
    d["floors"] = pd.to_numeric(d.floor_count, errors="coerce")
    d["frontw"] = pd.to_numeric(d.frontage_width, errors="coerce")
    d["roadw"] = pd.to_numeric(d.road_width, errors="coerce")
    d["beds"] = pd.to_numeric(d.bedroom_count, errors="coerce")
    d["baths"] = pd.to_numeric(d.bathroom_count, errors="coerce")
    return d


def agg(d, key, prefix):
    g = d.groupby(key)
    t = pd.DataFrame({f"{prefix}_med": g.z.median(), f"{prefix}_n": g.size(),
                      f"{prefix}_q25": g.z.quantile(0.25), f"{prefix}_q75": g.z.quantile(0.75)})
    if prefix == "ext_s":
        t["ext_s_area_med"] = g.log_area.median()
        t["ext_s_floors_med"] = g.floors.median()
        t["ext_s_frontw_med"] = g.frontw.median()
        t["ext_s_roadw_med"] = g.roadw.median()
    return t


def main():
    ext = load_external()
    ours = load()
    o = pd.DataFrame({"listing_uid": ours.listing_uid})
    o["key_d"] = [spatial_key(p, q) for p, q in zip(ours.province, ours.district_old)]
    o["key_s"] = np.where(ours.street.notna(), o.key_d.fillna("") + "|" + ours.street.map(street_key), None)
    o["front"] = ours.property_type.map({"Nhà mặt phố, mặt tiền": "mt", "Nhà ngõ, hẻm": "hem"}).fillna("na")

    td = agg(ext, "key_d", "ext_d")
    ts = agg(ext[ext.key_s.notna()], "key_s", "ext_s")
    tdf = ext.groupby(["key_d", "front"]).z.agg(ext_df_med="median", ext_df_n="size")
    tsf = ext[ext.key_s.notna()].groupby(["key_s", "front"]).z.agg(ext_sf_med="median", ext_sf_n="size")

    o = o.merge(td, left_on="key_d", right_index=True, how="left")
    o = o.merge(ts, left_on="key_s", right_index=True, how="left")
    o = o.merge(tdf, left_on=["key_d", "front"], right_index=True, how="left")
    o = o.merge(tsf, left_on=["key_s", "front"], right_index=True, how="left")
    # shrunk street value (towards the district), and the street's premium over its district
    m = 5.0
    o["ext_s_shrunk"] = (o.ext_s_med.fillna(0) * o.ext_s_n.fillna(0) + m * o.ext_d_med) / (o.ext_s_n.fillna(0) + m)
    o["ext_s_premium"] = o.ext_s_med - o.ext_d_med
    o["ext_sf_shrunk"] = (o.ext_sf_med.fillna(0) * o.ext_sf_n.fillna(0) + m * o.ext_df_med) / (o.ext_sf_n.fillna(0) + m)
    cols = ["listing_uid"] + [c for c in o.columns if c.startswith("ext_")]
    o[cols].to_csv(OUT, index=False)
    # key-level tables, so a new listing can be looked up without the 1.2 M external rows (predictor.py)
    td.to_csv(os.path.join(PROC, "ext_prior_district.csv"))
    ts.to_csv(os.path.join(PROC, "ext_prior_street.csv"))
    tdf.to_csv(os.path.join(PROC, "ext_prior_district_front.csv"))
    tsf.to_csv(os.path.join(PROC, "ext_prior_street_front.csv"))
    cov = o.groupby(ours.province.values).agg(n=("listing_uid", "size"), district=("ext_d_med", lambda s: s.notna().mean()),
                                              street=("ext_s_med", lambda s: s.notna().mean()),
                                              street_n_med=("ext_s_n", "median"))
    print(cov.sort_values("n", ascending=False).head(12).round(3).to_string())
    print(f"overall: district prior {o.ext_d_med.notna().mean()*100:.1f}%, street prior {o.ext_s_med.notna().mean()*100:.1f}% "
          f"(street n median {o.ext_s_n.median():.0f}); street+frontage {o.ext_sf_med.notna().mean()*100:.1f}%")
    z_ours = np.log(ours.price_vnd / ours.land_area_m2)
    for c in ["ext_d_med", "ext_s_med", "ext_s_shrunk", "ext_sf_shrunk"]:
        ok = o[c].notna()
        print(f"corr(log ppm2 ours, {c}) = {np.corrcoef(z_ours[ok], o.loc[ok, c])[0, 1]:.3f} on {ok.sum():,} rows")
    print("written", OUT)


if __name__ == "__main__":
    main()
