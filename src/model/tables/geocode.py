#!/usr/bin/env python
"""Street-centroid geocoding with the public Nominatim (OpenStreetMap) service.

One query per unique (province, district_old, ward, street) in housing_merged.csv, at most one request per second
(Nominatim usage policy), results cached line by line so the run can be resumed. No house numbers are sent, so
the coordinates are street centroids, not the house itself; when the street is unknown the ward or district
centroid is used and the `geo_level` column says so.

Outputs (data/external/):
    geocode_cache.csv     raw cache: one line per query string
    geocode_streets.csv   province, district_old, ward, street, lat, lon, geo_level, display_name
"""
import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from src.external.address import NEW_TO_OLD, ascii_key  # noqa: E402
from src.model.data import PROC, ROOT  # noqa: E402

EXT = os.path.join(ROOT, "data", "external")
CACHE = os.path.join(EXT, "geocode_cache.csv")
OUT = os.path.join(EXT, "geocode_streets.csv")
URL = "https://nominatim.openstreetmap.org/search"
UA = "house-price-course-project/0.1 (student project; geocoding street centroids)"
MIN_INTERVAL = 1.1
_last = [0.0]


def _get(q):
    wait = MIN_INTERVAL - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    params = dict(q=q, format="jsonv2", limit=5, countrycodes="vn", addressdetails=1)
    req = urllib.request.Request(URL + "?" + urllib.parse.urlencode(params), headers={"User-Agent": UA})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                _last[0] = time.time()
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001
            _last[0] = time.time()
            time.sleep(5 * (attempt + 1))
            err = e
    raise RuntimeError(f"nominatim failed for {q!r}: {err!r}")


def province_ok(res, province):
    """The hit must lie in the (new) province or in one of the old provinces merged into it."""
    names = {ascii_key(province)} | {ascii_key(o) for o in NEW_TO_OLD.get(province, [])}
    if province == "Hồ Chí Minh":
        names |= {"thanh pho ho chi minh", "ho chi minh city", "sai gon"}
    addr = res.get("address", {})
    fields = [addr.get(k, "") for k in ("state", "city", "province", "region", "county")] + [res.get("display_name", "")]
    blob = " | ".join(ascii_key(f) for f in fields)
    return any(n and n in blob for n in names)


_PLACE_OK = {"neighbourhood", "hamlet", "quarter", "village", "suburb", "locality", "residential", "square"}


def pick(results, province, want_street):
    """First acceptable hit; for streets, average the coordinates of all segments of that street (same name)."""
    hits = []
    for r in results:
        if not province_ok(r, province):
            continue
        cat = r.get("category") or r.get("class")
        if want_street and not (cat == "highway" or (cat == "place" and r.get("type") in _PLACE_OK)):
            continue
        if hits and r.get("name") != hits[0].get("name"):
            continue
        hits.append(r)
        if not want_street:
            break
    if not hits:
        return None
    out = dict(hits[0])
    out["lat"] = sum(float(h["lat"]) for h in hits) / len(hits)
    out["lon"] = sum(float(h["lon"]) for h in hits) / len(hits)
    return out


class Cache:
    def __init__(self):
        self.rows = {}
        if os.path.exists(CACHE):
            c = pd.read_csv(CACHE, sep="\t", keep_default_na=False, quoting=3)
            for d in c.to_dict("records"):
                self.rows[d["query"]] = d
        self.fh = open(CACHE, "a", encoding="utf-8")
        if not self.rows:
            self.fh.write("query\tok\tlat\tlon\tcls\ttyp\tdisplay_name\n")
        self.n_new = 0

    def lookup(self, q, province, want_street):
        if q in self.rows:
            d = self.rows[q]
            return d if str(d["ok"]) == "1" else None
        res = pick(_get(q), province, want_street)
        d = dict(query=q, ok=1 if res else 0, lat=res["lat"] if res else "", lon=res["lon"] if res else "",
                 cls=(res.get("category") or res.get("class", "")) if res else "", typ=res.get("type", "") if res else "",
                 display_name=res.get("display_name", "").replace("\t", " ") if res else "")
        self.rows[q] = d
        self.fh.write("\t".join(str(d[k]) for k in ["query", "ok", "lat", "lon", "cls", "typ", "display_name"]) + "\n")
        self.fh.flush()
        self.n_new += 1
        return d if res else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="run three test queries and print the raw answers")
    ap.add_argument("--limit", type=int, default=0, help="street queries for the N most-listed combos only (wards: all)")
    a = ap.parse_args()
    if a.probe:
        for q in ["Lê Văn Sỹ, Phường Phú Nhuận, Hồ Chí Minh", "Đường Lê Văn Sỹ, Phường Phú Nhuận, Hồ Chí Minh",
                  "Lê Văn Sỹ, Hồ Chí Minh", "Rạch Bùng Binh, Phường Nhiêu Lộc, Hồ Chí Minh", "Hà Trì, Phường Hà Đông, Hà Nội"]:
            res = _get(q)
            print(q, "->", [(r.get("category"), r.get("type"), r.get("display_name")[:70], province_ok(r, q.split(", ")[-1])) for r in res[:3]])
        return
    df = pd.read_csv(os.path.join(PROC, "housing_merged.csv"), usecols=["province", "district_old", "ward", "street"],
                     low_memory=False)
    df = df[df.province.notna() & df.district_old.notna()]
    # most-listed combos first, so a partial run already covers most listings
    combos = (df.fillna({"ward": "", "street": ""}).groupby(["province", "district_old", "ward", "street"]).size()
              .rename("n").reset_index().sort_values("n", ascending=False).reset_index(drop=True))
    combos["ward"] = combos.ward.replace("", np.nan)
    combos["street"] = combos.street.replace("", np.nan)
    cache = Cache()
    t0 = time.time()
    # wards first (702 queries): ward centroids are the fallback for every street and the anchor for osm_streets.py
    wards = combos[["province", "ward"]].dropna().drop_duplicates()
    for j, (P, W) in enumerate(zip(wards.province, wards.ward)):
        cache.lookup(f"{W}, {P}", P, False)
        if (j + 1)% 100 == 0:
            print(f"{time.strftime('%H:%M:%S')} wards {j+1}/{len(wards)}, {cache.n_new} new queries", flush=True)
    wrows = []
    for P, W in zip(wards.province, wards.ward):
        h = cache.rows.get(f"{W}, {P}")
        if h and str(h["ok"]) == "1":
            wrows.append(dict(province=P, ward=W, lat=h["lat"], lon=h["lon"], display_name=h["display_name"]))
    pd.DataFrame(wrows).to_csv(os.path.join(EXT, "geocode_wards.csv"), index=False)
    print(f"ward centroids: {len(wrows)}/{len(wards)}", flush=True)
    if a.limit:  # the limit applies to the street queries only: ward centroids are needed for every listing
        combos = combos.head(a.limit)
    rows = []
    for i, r in combos.iterrows():
        P, D, W, S = r.province, r.district_old, r.ward if isinstance(r.ward, str) else "", r.street if isinstance(r.street, str) else ""
        hit, level = None, ""
        if S:
            for q, lv in [(f"{S}, {W}, {P}" if W else None, "street_ward"), (f"Đường {S}, {W}, {P}" if W else None, "street_ward_prefix"),
                          (f"{S}, {P}", "street_province")]:
                if q is None:
                    continue
                hit = cache.lookup(q, P, True)
                if hit:
                    level = lv
                    break
        if hit is None and W:
            for q, lv in [(f"{W}, {P}", "ward")]:
                hit = cache.lookup(q, P, False)
                if hit:
                    level = lv
                    break
        if hit is None:
            hit = cache.lookup(f"{D}, {P}", P, False)
            level = "district" if hit else "none"
            if hit is None:
                hit = cache.lookup(f"{P}, Việt Nam", P, False)
                level = "province" if hit else "none"
        rows.append(dict(province=P, district_old=D, ward=W, street=S, lat=hit["lat"] if hit else None,
                         lon=hit["lon"] if hit else None, geo_level=level, display_name=hit["display_name"] if hit else ""))
        if (i + 1)% 100 == 0 or i == len(combos) - 1:
            done = pd.DataFrame(rows)
            done.to_csv(OUT, index=False)
            lv = done.geo_level.value_counts().to_dict()
            print(f"{time.strftime('%H:%M:%S')} {i+1}/{len(combos)} combos, {cache.n_new} new queries, "
                  f"{(time.time()-t0)/60:.0f} min, levels {lv}", flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
