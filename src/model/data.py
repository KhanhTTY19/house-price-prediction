"""Load the merged table, hold out a test set by house group, make group folds."""
import os
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROC = os.path.join(ROOT, "data", "processed")
QC = os.path.join(PROC, "qc")
FIG = os.path.join(ROOT, "docs", "figures")

# columns that must never become features (target leakage / identifiers / raw text)
FORBIDDEN = ["price_vnd", "price_per_m2_vnd", "price_raw", "outlier_price_per_m2", "title", "description",
             "url", "listing_uid", "listing_id", "posted_date", "house_group_id", "split_group", "filled_from_text",
             "osm_id", "geo_source"]


def load():
    df = pd.read_csv(os.path.join(PROC, "housing_merged.csv"), low_memory=False)
    df = df[df.price_vnd.notna() & df.land_area_m2.notna() & df.district_old.notna()].reset_index(drop=True)
    df["split_group"] = split_groups(df)
    return df


def split_groups(df, area_tol=0.05):
    """Grouping used for every split in the modelling (held-out test and all folds). It joins the cleaning step's
    house_group_id (same province + ward + street + exact land area) with links that catch the same house typed a
    little differently (round 3 audit: about 5% of test rows had such a copy in dev):
      - same province + old district + street + price, land area within `area_tol`, same number of floors;
      - identical description (normalised, at least 80 characters);
      - same own coordinate point + price + land area rounded to 1 m2.
    Connected components (union-find) of these links; returns one integer id per row."""
    n = len(df)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union_by(keys):
        first = {}
        for i, k in enumerate(keys):
            if k is None:
                continue
            j = first.setdefault(k, i)
            if j != i:
                a, b = find(i), find(j)
                if a != b:
                    parent[max(a, b)] = min(a, b)

    union_by(list(df.house_group_id.values))
    desc = df.description.fillna("").astype(str).map(lambda t: re.sub(r"\W+", " ", t.lower()).strip())
    union_by([t if len(t) >= 80 else None for t in desc])
    if "latitude" in df:
        pt = df.latitude.round(5).astype(str) + "," + df.longitude.round(5).astype(str) + "|" + df.price_vnd.astype(str) + "|" + df.land_area_m2.round(0).astype(str)
        union_by([k if not pd.isna(a) else None for k, a in zip(pt, df.latitude)])
    floors = pd.to_numeric(df.num_floors, errors="coerce").fillna(-1).values
    area = df.land_area_m2.values.astype(float)
    key = (df.province.astype(str) + "|" + df.district_old.astype(str) + "|" + df.street.fillna("").astype(str) + "|" + df.price_vnd.astype(str)).values
    has_street = df.street.notna().values
    order = pd.DataFrame({"k": key, "f": floors, "a": area})[has_street]
    for _, g in order.groupby(["k", "f"]):
        if len(g) < 2:
            continue
        idx, a = g.index.values, g.a.values
        srt = np.argsort(a)
        idx, a = idx[srt], a[srt]
        for i in range(1, len(a)):  # sorted areas: link neighbours within the tolerance (chains are intended)
            if a[i] <= a[i - 1] * (1 + area_tol):
                x, y = find(idx[i]), find(idx[i - 1])
                if x != y:
                    parent[max(x, y)] = min(x, y)
    roots = np.array([find(i) for i in range(n)])
    return pd.factorize(roots)[0]


def holdout(df, test_size=0.15, seed=2025):
    """Return (dev_idx, test_idx). The split is written once to qc/model_split.csv and re-used afterwards."""
    path = os.path.join(QC, "model_split.csv")
    if os.path.exists(path):
        sp = pd.read_csv(path).set_index("listing_uid")["split"]
        s = df.listing_uid.map(sp)
        if s.isna().any():
            raise RuntimeError("model_split.csv does not cover all rows; delete it to re-split")
        return np.where(s == "dev")[0], np.where(s == "test")[0]
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    dev, test = next(gss.split(df, groups=df.split_group))
    out = pd.DataFrame({"listing_uid": df.listing_uid, "split": "dev"})
    out.loc[test, "split"] = "test"
    out.to_csv(path, index=False)
    return dev, test


def group_folds(groups, k=5, seed=0):
    """Fold id per row; whole house groups stay in one fold (same scheme as readiness_check.py)."""
    ug = pd.unique(np.asarray(groups))
    rng = np.random.RandomState(seed)
    rng.shuffle(ug)
    fid = {g: i % k for i, g in enumerate(ug)}
    return np.array([fid[g] for g in groups])


def split_balance(df, dev, test):
    """Share of province / property_type / source on each side, to check the holdout is representative."""
    rows = []
    for col in ["province", "property_type", "source"]:
        a = df.iloc[dev][col].value_counts(normalize=True)
        b = df.iloc[test][col].value_counts(normalize=True)
        for k in a.index[:8]:
            rows.append(dict(column=col, value=k, dev_pct=round(100 * a.get(k, 0), 1), test_pct=round(100 * b.get(k, 0), 1)))
    return pd.DataFrame(rows)
