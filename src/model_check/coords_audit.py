#!/usr/bin/env python
"""Quality audit of the listings' own coordinates (data version 2) against the address-based coordinates of round 2.

Nothing here reads the price. Checks, per coordinate tier (source x geo_quality, Nhà Tốt split by whether the API
ties the point to an OpenStreetMap object):
  1. missing coordinates;
  2. duplicated points: how many listings share the exact same point, and whether one point serves several streets
     (a sign of an area centroid rather than a street or house position);
  3. administrative position: is the nearest ward centroid (Nominatim, geocode_wards.csv) in the listing's own
     province; distance to the centroid of the listing's own ward; distance to the median point of its district;
  4. distance to the round-2 address-based coordinate (extra.old_coords), by the level of that coordinate.
Outputs: qc/geo_audit_tiers.csv, qc/geo_audit_distance_old.csv, qc/geo_audit_points.csv, docs/figures/geo_audit.png
Run after the look-up tables of round 2 exist (tables/geocode.py, osm_streets.py, external_coords.py):
    python src/model_check/coords_audit.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.neighbors import BallTree  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.model.data import FIG, QC, ROOT, load  # noqa: E402
from src.model.extra import EARTH_KM, haversine, old_coords  # noqa: E402

TIER_ORDER = ["Nhà Tốt API, OSM object", "Nhà Tốt API, no OSM object", "Alonhadat street_verified",
              "Alonhadat district_plausible", "no coordinates"]


def tier_of(d):
    q = d.geo_quality.fillna("").astype(str)
    return np.select([(q == "api") & d.osm_id.notna(), q == "api", q == "street_verified", q == "district_plausible"],
                     TIER_ORDER[:4], TIER_ORDER[4])


def main():
    d = load()
    d["tier"] = tier_of(d)
    has = d.latitude.notna() & d.longitude.notna()
    lat, lon = d.latitude.values, d.longitude.values

    # ---- 2. duplicated points ---------------------------------------------------------------------------
    d["pt"] = np.where(has, d.latitude.round(6).astype(str) + "," + d.longitude.round(6).astype(str), "")
    share = d[has].groupby("pt").listing_uid.transform("size")
    d.loc[has, "pt_n"] = share
    streets = d[has & d.street.notna()].groupby("pt").street.nunique()
    d["pt_streets"] = d.pt.map(streets)

    # ---- 3. administrative position ---------------------------------------------------------------------
    w = pd.read_csv(os.path.join(ROOT, "data", "external", "geocode_wards.csv")).dropna(subset=["lat", "lon"])
    tree = BallTree(np.radians(w[["lat", "lon"]].values), metric="haversine")
    _, ind = tree.query(np.radians(np.c_[lat[has], lon[has]]), k=1)
    d.loc[has, "nearest_ward_province"] = w.province.values[ind[:, 0]]
    d["province_mismatch"] = np.where(has, d.nearest_ward_province != d.province, np.nan)
    wk = w.assign(k=w.province + "|" + w.ward).drop_duplicates("k").set_index("k")
    own_w = wk.reindex((d.province.astype(str) + "|" + d.ward.fillna("").astype(str)).values)
    d["km_to_own_ward_centroid"] = haversine(lat, lon, own_w.lat.values, own_w.lon.values)
    dm = d[has].groupby(["province", "district_old"])[["latitude", "longitude"]].median()
    dmr = dm.reindex(pd.MultiIndex.from_frame(d[["province", "district_old"]]))
    d["km_to_district_median"] = haversine(lat, lon, dmr.latitude.values, dmr.longitude.values)

    # ---- 4. distance to the round-2 address-based coordinate -------------------------------------------------
    o = old_coords(d)
    d["old_level"] = o.geo_level.values
    d["km_to_old"] = haversine(lat, lon, o.lat.values, o.lon.values)

    # ---- tier table -----------------------------------------------------------------------------------------
    rows = []
    for t in TIER_ORDER:
        g = d[d.tier == t]
        gh = g[g.latitude.notna()]
        r = dict(tier=t, listings=len(g), share_of_all=len(g) / len(d))
        if len(gh):
            r.update(point_shared_by_5_plus=(gh.pt_n >= 5).mean(), point_shared_by_20_plus=(gh.pt_n >= 20).mean(),
                     point_serves_2_plus_streets=(gh.pt_streets >= 2).mean(),
                     nearest_ward_in_other_province=gh.province_mismatch.astype(float).mean(),
                     over_5km_from_own_ward_centroid=(gh.km_to_own_ward_centroid > 5).mean(),
                     over_15km_from_district_median=(gh.km_to_district_median > 15).mean(),
                     median_km_to_old=gh.km_to_old.median(), p90_km_to_old=gh.km_to_old.quantile(0.9),
                     within_1km_of_old=(gh.km_to_old <= 1).mean())
        rows.append(r)
    g = d[has]
    rows.append(dict(tier="all with coordinates", listings=len(g), share_of_all=len(g) / len(d),
                     point_shared_by_5_plus=(g.pt_n >= 5).mean(), point_shared_by_20_plus=(g.pt_n >= 20).mean(),
                     point_serves_2_plus_streets=(g.pt_streets >= 2).mean(),
                     nearest_ward_in_other_province=g.province_mismatch.astype(float).mean(),
                     over_5km_from_own_ward_centroid=(g.km_to_own_ward_centroid > 5).mean(),
                     over_15km_from_district_median=(g.km_to_district_median > 15).mean(),
                     median_km_to_old=g.km_to_old.median(), p90_km_to_old=g.km_to_old.quantile(0.9),
                     within_1km_of_old=(g.km_to_old <= 1).mean()))
    tiers = pd.DataFrame(rows)
    tiers.to_csv(os.path.join(QC, "geo_audit_tiers.csv"), index=False)

    lvl_name = {0: "old: street (sure)", 1: "old: street (less sure)", 2: "old: ward centroid", 3: "old: district", 4: "old: province", 5: "old: none"}
    dist = (d[has & d.km_to_old.notna()].assign(old=lambda x: x.old_level.map(lvl_name))
            .groupby(["tier", "old"]).km_to_old.describe(percentiles=[0.5, 0.75, 0.9])
            [["count", "50%", "75%", "90%"]].rename(columns={"50%": "median_km", "75%": "p75_km", "90%": "p90_km"}).reset_index())
    dist.to_csv(os.path.join(QC, "geo_audit_distance_old.csv"), index=False)
    d[["listing_uid", "source", "tier", "pt_n", "pt_streets", "province_mismatch", "km_to_own_ward_centroid",
       "km_to_district_median", "old_level", "km_to_old"]].to_csv(os.path.join(QC, "geo_audit_points.csv"), index=False)

    pd.set_option("display.width", 220)
    print(tiers.round(3).to_string(index=False))
    print(dist.round(2).to_string(index=False))
    # province mismatches: where do they come from (a mismatch next to a province border is usually harmless)
    mm = d[d.province_mismatch == 1]
    print(f"province mismatches: {len(mm)}; of these more than 5 km from their own ward centroid: {(mm.km_to_own_ward_centroid > 5).sum()}")

    # ---- figure: distance to the old coordinate, per tier ------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    colors = {"Nhà Tốt API, OSM object": "#2a6fdb", "Nhà Tốt API, no OSM object": "#e8833a",
              "Alonhadat street_verified": "#2e9e6b", "Alonhadat district_plausible": "#9a5bd1"}
    bins = np.logspace(-2.5, 1.7, 50)
    for t, c in colors.items():
        v = d[(d.tier == t) & d.km_to_old.notna()].km_to_old.clip(lower=10 ** -2.5)
        if len(v):
            ax[0].hist(v, bins=bins, histtype="step", lw=2, color=c, density=True, label=f"{t} (n={len(v)})")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("distance to the round-2 address-based point (km, log scale)")
    ax[0].set_ylabel("density")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title("Own coordinates against address-based coordinates", loc="left", fontsize=10)
    t2 = tiers[tiers.tier.isin(colors)].set_index("tier")
    ax[1].barh(range(len(t2)), t2.point_shared_by_5_plus.values * 100, color=[colors[t] for t in t2.index], height=0.6)
    ax[1].set_yticks(range(len(t2)))
    ax[1].set_yticklabels(t2.index, fontsize=8.5)
    ax[1].invert_yaxis()
    for i, v in enumerate(t2.point_shared_by_5_plus.values * 100):
        ax[1].text(v + 1, i, f"{v:.0f}%", va="center", fontsize=8.5)
    ax[1].set_xlim(0, 100)
    ax[1].set_xlabel("listings whose exact point is shared by 5 or more listings (%)")
    ax[1].set_title("Duplicated points", loc="left", fontsize=10)
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
        a_.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "geo_audit.png"), dpi=160)
    print("saved", os.path.join(FIG, "geo_audit.png"))


if __name__ == "__main__":
    main()
