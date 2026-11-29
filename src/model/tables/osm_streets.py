#!/usr/bin/env python
"""Offline street geocoding from the OpenStreetMap Vietnam extract (Geofabrik .osm.pbf).

1. one pass over the extract: every named highway way -> (normalised name, centroid); named place nodes
   (hamlets / neighbourhoods, which show up as 'street' in listings) are kept as well
2. for each (province, ward, street) of ours: the segments whose name matches, within R km of the ward centroid
   (geocode_wards.csv, from Nominatim) -> mean of their centroids. Streets with the same name in another part of
   the province are excluded by the radius.

Outputs: data/external/osm/osm_named_ways.parquet, data/external/osm_streets.csv
"""
import os
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from src.external.address import ascii_key  # noqa: E402
from src.model.data import PROC, ROOT  # noqa: E402

EXT = os.path.join(ROOT, "data", "external")
OSM = os.path.join(EXT, "osm")
PBF = os.path.join(OSM, "vietnam-latest.osm.pbf")
WAYS = os.path.join(OSM, "osm_named_ways.parquet")
OUT = os.path.join(EXT, "osm_streets.csv")
_PREFIX = re.compile(r"^(duong|pho|dai lo|quoc lo|ql|tinh lo|tl|huong lo|hl|hem|ngo|ngach|kiet|duong so|so)\s+")
_PLACES = {"neighbourhood", "hamlet", "village", "quarter", "suburb", "locality"}
R_NEAR, R_FAR = 4.0, 12.0


def name_key(s):
    k = ascii_key(s)
    for _ in range(2):
        k2 = _PREFIX.sub("", k)
        if k2 == k or not k2:
            break
        k = k2
    return k


def extract():
    import osmium

    class H(osmium.SimpleHandler):
        def __init__(self):
            super().__init__()
            self.rows = []

        def way(self, w):
            if "highway" in w.tags and "name" in w.tags:
                la, lo, n = 0.0, 0.0, 0
                for nd in w.nodes:
                    if nd.location.valid():
                        la += nd.location.lat
                        lo += nd.location.lon
                        n += 1
                if n:
                    self.rows.append((name_key(w.tags["name"]), la / n, lo / n, "way"))

        def node(self, nd):
            if "place" in nd.tags and nd.tags["place"] in _PLACES and "name" in nd.tags and nd.location.valid():
                self.rows.append((name_key(nd.tags["name"]), nd.location.lat, nd.location.lon, "place"))

    t0 = time.time()
    h = H()
    h.apply_file(PBF, locations=True, idx="flex_mem")
    t = pd.DataFrame(h.rows, columns=["name_key", "lat", "lon", "kind"])
    t = t[t.name_key != ""]
    t.to_parquet(WAYS, index=False)
    print(f"{len(t):,} named ways / places in {time.time()-t0:.0f}s ({t.name_key.nunique():,} distinct names)", flush=True)
    return t


def haversine(lat1, lon1, lat2, lon2):
    a, b, c, e = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((e - b) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def main():
    if "--extract-only" in sys.argv:
        extract()
        return
    ways = pd.read_parquet(WAYS) if os.path.exists(WAYS) else extract()
    by_name = {k: g for k, g in ways.groupby("name_key")}
    wards = pd.read_csv(os.path.join(EXT, "geocode_wards.csv")).drop_duplicates(["province", "ward"])
    wc = {(p, w): (la, lo) for p, w, la, lo in zip(wards.province, wards.ward, wards.lat, wards.lon)}
    df = pd.read_csv(os.path.join(PROC, "housing_merged.csv"), usecols=["province", "district_old", "ward", "street"],
                     low_memory=False)
    combos = df.dropna(subset=["province", "ward", "street"]).drop_duplicates(["province", "district_old", "ward", "street"])
    rows, miss_ward, miss_name = [], 0, 0
    for r in combos.itertuples(index=False):
        c = wc.get((r.province, r.ward))
        if c is None:
            miss_ward += 1
            continue
        g = by_name.get(name_key(r.street))
        if g is None:
            miss_name += 1
            continue
        dkm = haversine(g.lat.values, g.lon.values, c[0], c[1])
        near = dkm <= R_NEAR
        if near.any():
            rows.append(dict(province=r.province, district_old=r.district_old, ward=r.ward, street=r.street,
                             lat=g.lat.values[near].mean(), lon=g.lon.values[near].mean(), n_segments=int(near.sum()),
                             min_km=float(dkm[near].min()), level="osm_street"))
        elif dkm.min() <= R_FAR:
            i = int(np.argmin(dkm))
            rows.append(dict(province=r.province, district_old=r.district_old, ward=r.ward, street=r.street,
                             lat=g.lat.values[i], lon=g.lon.values[i], n_segments=1, min_km=float(dkm[i]), level="osm_street_far"))
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(f"combos {len(combos):,}: matched {len(out):,} ({(out.level=='osm_street').sum():,} within {R_NEAR} km, "
          f"{(out.level=='osm_street_far').sum():,} within {R_FAR} km); no ward centroid {miss_ward:,}; name not in OSM {miss_name:,}")
    print("written", OUT)


if __name__ == "__main__":
    main()
