"""Approximate coordinates for Alonhadat listings via OpenStreetMap Nominatim (street + district + province).

Why: Nhà Tốt's API returns the property coordinates (latitude/longitude, geocoded by OpenStreetMap: `location_id`
= 'osm:W...'); Alonhadat gives only a text address. Geocoding the Alonhadat street with the same map gives a point of
the same nature (street level), so both sources can share the columns latitude/longitude.

Policy compliance (https://operations.osmfoundation.org/policies/nominatim/): at most 1 request per second, identifying
User-Agent, results cached (one request per unique street+district+province), resumable. Data: (c) OpenStreetMap
contributors, ODbL.

Output: data/external/alonhadat_geocode_osm.csv  (one row per unique query; blank lat/lon = no match)
Run:    python src/external/geocode_alonhadat.py
"""
import csv
import os
import re
import sys
import time

import pandas as pd
import requests

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "data", "external", "alonhadat_geocode_osm.csv")
HEAD = {"User-Agent": "HUST-IT4142E-student-project/0.2 (educational; contact via university course)"}
URL = "https://nominatim.openstreetmap.org/search"
FIELDS = ["street", "district_old", "province", "query_used", "lat", "lon", "osm_type", "osm_class", "osm_kind", "display_name"]


def short_district(d):
    return re.sub(r"^(Thành phố|Quận|Huyện|Thị xã)\s+", "", str(d))


def ask(q):
    r = requests.get(URL, params={"q": q, "format": "jsonv2", "limit": 1, "countrycodes": "vn"}, headers=HEAD, timeout=40)
    r.raise_for_status()
    j = r.json()
    return j[0] if j else None


def main():
    a = pd.read_csv(os.path.join(ROOT, "data", "processed", "alonhadat_clean.csv"),
                    usecols=["street", "district_old", "province"], low_memory=False)
    keys = a.dropna(subset=["street", "district_old", "province"]).drop_duplicates().reset_index(drop=True)
    done = set()
    if os.path.exists(OUT):
        prev = pd.read_csv(OUT, usecols=["street", "district_old", "province"])
        done = set(map(tuple, prev.values))
    todo = [tuple(r) for r in keys[["street", "district_old", "province"]].values if tuple(r) not in done]
    print(f"unique street+district+province: {len(keys)}; already done: {len(done)}; to do: {len(todo)}", flush=True)
    new_file = not os.path.exists(OUT)
    with open(OUT, "a", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for i, (street, dist, prov) in enumerate(todo, 1):
            hit, used = None, ""
            for q in (f"{street}, {short_district(dist)}, {prov}", f"{street}, {short_district(dist)}"):
                try:
                    hit = ask(q)
                except requests.RequestException as e:
                    print("request error, stopping (resume later):", repr(e)[:100], flush=True)
                    return
                time.sleep(1.1)  # <= 1 request per second
                if hit:
                    used = q
                    break
            w.writerow({"street": street, "district_old": dist, "province": prov, "query_used": used,
                        "lat": hit["lat"] if hit else "", "lon": hit["lon"] if hit else "",
                        "osm_type": hit.get("osm_type", "") if hit else "", "osm_class": hit.get("category", hit.get("class", "")) if hit else "",
                        "osm_kind": hit.get("type", "") if hit else "", "display_name": hit.get("display_name", "") if hit else ""})
            fh.flush()
            if i % 50 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
