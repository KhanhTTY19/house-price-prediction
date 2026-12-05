"""Append ads that are NOT yet in data/raw/nhatot_raw.csv from a second crawl file, so the project keeps ONE raw file.

Why: one API query only serves its first 20000 results, so a province-wide crawl is truncated for big provinces. Slicing by
district (crawl_nhatot.py --area-v2 ...) reaches the rest. That crawl writes data/raw/nhatot_areas_raw.csv; this script
appends the ads whose list_id is new (existing rows are never changed), then removes the temporary file and its checkpoint.

Run:  python src/collect/append_new_nhatot.py
"""
import csv
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "collect"))
from crawl_nhatot import COLUMNS  # noqa: E402

RAW = os.path.join(ROOT, "data", "raw", "nhatot_raw.csv")
NEW = os.path.join(ROOT, "data", "raw", "nhatot_areas_raw.csv")


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        assert rd.fieldnames == COLUMNS, f"unexpected columns in {path}"
        return list(rd)


def main():
    old, new = read(RAW), read(NEW)
    known = {r["list_id"] for r in old}
    fresh, seen = [], set()
    for r in new:
        i = r["list_id"]
        if i not in known and i not in seen:
            fresh.append(r); seen.add(i)
    with open(RAW, "rb") as f:                      # make sure the last line ends with a newline before appending
        f.seek(-1, 2); needs_nl = f.read(1) not in (b"\n", b"\r")
    with open(RAW, "a", encoding="utf-8", newline="") as f:
        if needs_nl:
            f.write("\r\n")
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writerows(fresh)
    back = read(RAW)
    assert len(back) == len(old) + len(fresh) and len({r["list_id"] for r in back}) == len(back)
    print(f"existing {len(old):,} | second crawl {len(new):,} | new ads appended {len(fresh):,} | file now {len(back):,}")
    for p in (NEW, NEW + ".state.sqlite3", NEW + ".tmp"):
        if os.path.exists(p):
            os.remove(p)
    print("temporary crawl file removed")


if __name__ == "__main__":
    main()
