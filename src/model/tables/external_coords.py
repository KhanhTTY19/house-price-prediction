#!/usr/bin/env python
"""Street centroids for Hồ Chí Minh from the QuangHoDev listings (Hugging Face), which carry lat/lng.

Median coordinate per (province|district, street) over the external listings -> data/external/street_coords_ext.csv.
A second, offline source of street coordinates next to the Nominatim run (geocode.py).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from src.external.address import spatial_key  # noqa: E402
from src.model.data import ROOT  # noqa: E402
from src.model.tables.external_prices import street_key  # noqa: E402

HF = os.path.join(ROOT, "data", "external", "hf")
OUT = os.path.join(ROOT, "data", "external", "street_coords_ext.csv")
OUT_L = os.path.join(ROOT, "data", "external", "ext_listings_coords.csv")


def main():
    parts = []
    cols = ["price_vnd", "area_m2", "published_listing_date", "type_of_property_norm"]
    for f in sorted(glob.glob(os.path.join(HF, "removed_outliers_data_*.parquet"))):
        t = pd.read_parquet(f, columns=["lat", "lng", "district_name", "street_name"] + cols)
        parts.append(t.rename(columns={"lng": "lon", "district_name": "district", "street_name": "street"}))
    for f in sorted(glob.glob(os.path.join(HF, "go-vap-data_*.parquet"))):
        t = pd.read_parquet(f, columns=["lat", "lon", "district", "street"] + cols)
        parts.append(t)
    d = pd.concat(parts, ignore_index=True)
    d["lat"], d["lon"] = pd.to_numeric(d.lat, errors="coerce"), pd.to_numeric(d.lon, errors="coerce")
    d = d[d.lat.between(10.3, 11.3) & d.lon.between(106.3, 107.2)].copy()
    # listing-level table for the geographic neighbour prior (external prices only)
    d["price_vnd"], d["area_m2"] = pd.to_numeric(d.price_vnd, errors="coerce"), pd.to_numeric(d.area_m2, errors="coerce")
    ok = d.price_vnd.ge(1e8) & d.area_m2.between(10, 5000) & (d.price_vnd / d.area_m2).between(1e6, 2e9)
    L = d[ok].drop_duplicates(["lat", "lon", "price_vnd", "area_m2"]).copy()
    L["z"] = np.log(L.price_vnd / L.area_m2)
    L["front"] = L.type_of_property_norm.map({"street_house": "mt", "private_house": "hem", "villa": "villa", "shophouse": "mt"})
    L[["lat", "lon", "z", "front", "area_m2"]].to_csv(OUT_L, index=False)
    print(f"{len(L):,} external HCM listings with coordinates and price -> {OUT_L}")
    d = d[d.street.notna() & d.district.notna()]
    d["key_d"] = [spatial_key("Hồ Chí Minh", x) for x in d.district]
    d["key_s"] = d.key_d + "|" + d.street.map(street_key)
    d = d[d.key_d.notna()]
    g = d.groupby("key_s").agg(lat=("lat", "median"), lon=("lon", "median"), n=("lat", "size"),
                               lat_sd=("lat", "std"), lon_sd=("lon", "std"))
    # drop streets whose listings scatter over > ~2 km (name shared by several streets in the district)
    spread_km = np.sqrt((g.lat_sd.fillna(0) * 111) ** 2 + (g.lon_sd.fillna(0) * 107) ** 2)
    g = g[spread_km < 2.0]
    g.reset_index().to_csv(OUT, index=False)
    print(f"{len(d):,} external HCM listings with coordinates -> {len(g):,} street centroids (n median {g.n.median():.0f})")


if __name__ == "__main__":
    main()
