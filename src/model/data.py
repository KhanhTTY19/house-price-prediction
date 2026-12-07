"""Load the merged table, hold out a test set by house group, make group folds."""
import os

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
    if "split_group" not in df:
        raise RuntimeError("housing_merged.csv has no split_group column: run src/clean/house_groups.py (last cleaning step)")
    return df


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
