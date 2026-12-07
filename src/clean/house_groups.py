"""Last step of cleaning / integration: one group id per house (`split_group`), used for every train / test split.

Notebook 03 already joins listings with the same province + ward + street + exact land area (`house_group_id`). A
check of the dev / test split in round 3 showed that about 5% of the test listings still had a copy of the same house
in dev under another `house_group_id`, typed a little differently (land area 60 against 61.5 m2, ward written with the
old or the new name, the same text with another area). This step joins those as well. Two listings are linked when
  1. same province + old district + street + price, land area within 5% and the same number of floors;
  2. the same description (lower case, punctuation removed, at least 80 characters);
  3. the same own coordinate point (5 decimals) + price + land area rounded to 1 m2.
`split_group` = connected components (union-find) of `house_group_id` and these links.

Manual check (42 pairs, 14 per rule, drawn at random among links between different house_group_id): rules 2 and 3
are almost always the same house re-posted; rule 1 joins a few different houses on the same street at the same
round price. A wrong join only makes the split stricter (two houses forced to the same side), it cannot leak.

Inputs : data/processed/housing_merged.csv (after src/clean/add_extra_fields.py)
Outputs: the same file with `split_group` next to `house_group_id`; data_dictionary.csv updated;
         qc/house_groups_links.csv (links per rule). Idempotent:
         python src/clean/house_groups.py
"""
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "clean"))
from common import save_csv  # noqa: E402

PROC = os.path.join(ROOT, "data", "processed")
QC = os.path.join(PROC, "qc")


def split_groups(df, area_tol=0.05):
    """One integer id per row: connected components of house_group_id and the three links of the module docstring.
    Also returns the number of new joins (between different components) made by each rule."""
    n = len(df)
    parent = np.arange(n)
    joins = {}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)
            return 1
        return 0

    def union_by(keys, name):
        first, k_join = {}, 0
        for i, k in enumerate(keys):
            if k is None:
                continue
            j = first.setdefault(k, i)
            if j != i:
                k_join += join(i, j)
        joins[name] = k_join

    union_by(list(df.house_group_id.values), "house_group_id (notebook 03)")
    desc = df.description.fillna("").astype(str).map(lambda t: re.sub(r"\W+", " ", t.lower()).strip())
    union_by([t if len(t) >= 80 else None for t in desc], "same description")
    pt = (df.latitude.round(5).astype(str) + "," + df.longitude.round(5).astype(str) + "|" + df.price_vnd.astype(str)
          + "|" + df.land_area_m2.round(0).astype(str))
    union_by([k if not pd.isna(a) else None for k, a in zip(pt, df.latitude)], "same point + price + area")
    floors = pd.to_numeric(df.num_floors, errors="coerce").fillna(-1).values
    key = (df.province.astype(str) + "|" + df.district_old.astype(str) + "|" + df.street.fillna("").astype(str) + "|"
           + df.price_vnd.astype(str)).values
    order = pd.DataFrame({"k": key, "f": floors, "a": df.land_area_m2.values.astype(float)})[df.street.notna().values]
    k_join = 0
    for _, g in order.groupby(["k", "f"]):
        if len(g) < 2:
            continue
        g = g.sort_values("a", kind="mergesort")
        idx, a = g.index.values, g.a.values
        for i in range(1, len(a)):  # sorted areas: link neighbours within the tolerance (chains are intended)
            if a[i] <= a[i - 1] * (1 + area_tol):
                k_join += join(idx[i], idx[i - 1])
    joins["same street + price, area within 5%, same floors"] = k_join
    roots = np.array([find(i) for i in range(n)])
    return pd.factorize(roots)[0], joins


def main():
    path = os.path.join(PROC, "housing_merged.csv")
    mg = pd.read_csv(path, low_memory=False)
    mg = mg.drop(columns=["split_group"], errors="ignore")
    sg, joins = split_groups(mg)
    pos = mg.columns.get_loc("house_group_id") + 1
    mg.insert(pos, "split_group", sg)
    save_csv(mg, path)
    links = pd.DataFrame({"rule": list(joins), "joins": list(joins.values())})
    links.to_csv(os.path.join(QC, "house_groups_links.csv"), index=False, encoding="utf-8-sig")
    print(links.to_string(index=False))
    print(f"house_group_id: {mg.house_group_id.nunique()} groups -> split_group: {mg.split_group.nunique()} groups "
          f"(largest {pd.Series(sg).value_counts().max()} listings)")

    dd_path = os.path.join(PROC, "data_dictionary.csv")
    dd = pd.read_csv(dd_path, encoding="utf-8-sig")
    dd = dd[dd["column"] != "split_group"]
    row = {c: "" for c in dd.columns}
    row.update(column="split_group", dtype="int64",
               description="Nhóm nhà dùng để chia train/test: house_group_id cộng các tin đăng lại có số liệu lệch nhẹ "
                           "(cùng đường + giá, diện tích lệch ≤ 5%, cùng số tầng; hoặc mô tả giống hệt; hoặc cùng tọa độ + "
                           "giá + diện tích). Không dùng làm feature",
               pct_missing_alonhadat=0.0, pct_missing_nhatot=0.0, n_unique=int(mg.split_group.nunique()))
    i = int(np.where(dd["column"].values == "house_group_id")[0][0]) + 1
    dd = pd.concat([dd.iloc[:i], pd.DataFrame([row])[dd.columns], dd.iloc[i:]], ignore_index=True)
    dd.to_csv(dd_path, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
