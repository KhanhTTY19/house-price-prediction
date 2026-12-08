"""Feature construction: structured columns and the target encoding of location.

Everything that learns from the target (target encoding) is fitted on the train rows of the fold at hand; train rows
get out-of-fold encodings so a row never sees its own price through the encoding. The unsupervised part (log
transforms, missing indicators, categorical codes) is computed once on all rows, which is safe because it does not
look at the price.
"""
import numpy as np
import pandas as pd

from .data import group_folds

# rental_income_vnd_month is not a model input: the text parser can read a sale price as a rent (audit T09). The
# column stays in the cleaned table.
NUMS = ["land_area_m2", "usable_area_m2", "width_m", "length_m", "num_floors", "num_bedrooms", "num_toilets",
        "road_width_m"]
# categorical columns, as integer codes (-1 = missing); CatBoost-TE receives them as cat_features
CATS = ["property_type", "direction", "legal_status", "legal_level", "furnishing_status", "source", "province", "ward_type"]
TICKS = ["has_dining_room", "has_kitchen", "has_rooftop", "has_parking", "alley_car_accessible", "shape_wide_back",
         "shape_narrow_back", "planning_affected", "no_completion_permit", "dilapidated", "land_not_converted",
         "other_condition"]
# raw string columns used as keys for target encoding
LOC = ["province", "district_old", "ward", "street"]

# target-encoding levels: name -> (key columns, parent level used as shrinkage prior)
TE_LEVELS = {
    "province": (["province"], None),
    "district": (["province", "district_old"], "province"),
    "ward": (["province", "district_old", "ward"], "district"),
    # street-level encodings (heavily shrunk towards the ward / district value; streets have few listings)
    "street": (["province", "district_old", "ward", "street"], "ward"),
    "street_d": (["province", "district_old", "street"], "district"),
}


def base_table(df):
    """Unsupervised features for all rows. Returns (X, keys, txt_cols)."""
    X = pd.DataFrame(index=df.index)
    X["log_area"] = np.log(df.land_area_m2.astype(float))
    for c in NUMS[1:]:
        v = pd.to_numeric(df[c], errors="coerce").astype(float)
        X[c] = np.log1p(v) if c == "usable_area_m2" else v
        if df[c].isna().mean() > 0.02:
            X[c + "_na"] = df[c].isna().astype(int)
    X["ratio_usable_land"] = pd.to_numeric(df.usable_area_m2, errors="coerce").astype(float) / df.land_area_m2
    for c in TICKS:
        if c in df:
            X[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    txt = [c for c in df.columns if c.startswith("txt_")]
    for c in txt:
        X[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    for c in CATS:
        X[c] = pd.Categorical(df[c].astype("string")).codes.astype(np.int16)  # -1 = missing
    keys = df[LOC].astype("string").fillna("NA").astype(str)
    return X, keys, txt


class FeatureBuilder:
    """Builds train / apply matrices for one fold.

    X, keys: outputs of base_table (all rows). y_log: log price for all rows (only train rows are read).
    groups: split_group for all rows (made by src/clean/house_groups.py; out-of-fold encodings inside the train part).
    te_smooth: one smoothing constant m, or a dict per level with a "default".
    """

    def __init__(self, X, keys, y_log, groups, te_levels, te_smooth=10.0):
        self.X = X
        self.y = np.asarray(y_log, dtype=float)
        self.z = self.y - X["log_area"].values  # log(price per m2): what the location encoding predicts
        self.groups = np.asarray(groups)
        self.te_levels = list(te_levels)
        self._m = dict(te_smooth) if isinstance(te_smooth, dict) else {}
        self.m = float(te_smooth) if not isinstance(te_smooth, dict) else float(te_smooth.get("default", 10.0))
        self._keys = {}
        for name in self.te_levels:
            cols = TE_LEVELS[name][0]
            k = keys[cols[0]].values.astype(str)
            for c in cols[1:]:
                k = np.char.add(np.char.add(k, "|"), keys[c].values.astype(str))
            self._keys[name] = k

    # ---- target encoding: enc(key) = (sum of z + m * parent) / (n + m) ----------------------------------------
    def _parent(self, name, vals, n, g):
        p = TE_LEVELS[name][1]
        while p is not None and p not in vals:
            p = TE_LEVELS[p][1]
        return vals[p] if p is not None else np.full(n, g)

    def te_fit(self, idx):
        z = self.z[idx]
        g = float(z.mean())
        tables, vals = {}, {}
        for name in self.te_levels:
            key = self._keys[name][idx]
            pv = self._parent(name, vals, len(idx), g)
            st = pd.DataFrame({"k": key, "z": z, "p": pv}).groupby("k").agg(s=("z", "sum"), n=("z", "size"), p=("p", "first"))
            m = float(self._m.get(name, self.m))
            enc = (st["s"] + m * st["p"]) / (st["n"] + m)
            tables[name] = enc.to_dict()
            vals[name] = pd.Series(key).map(tables[name]).values.astype(float)
        return {"tables": tables, "g": g}

    def te_apply(self, t, idx):
        """Unseen keys fall back to the parent level's value (then the global mean)."""
        out, vals = {}, {}
        for name in self.te_levels:
            key = self._keys[name][idx]
            pv = self._parent(name, vals, len(idx), t["g"])
            v = pd.Series(key).map(t["tables"][name]).values.astype(float)
            miss = np.isnan(v)
            v[miss] = pv[miss]
            vals[name] = v
            out["te_" + name] = v
        return pd.DataFrame(out)

    def te_oof(self, tr, seed=0, k=5):
        """Out-of-fold encodings for the train rows themselves (grouped folds inside the train part)."""
        fid = group_folds(self.groups[tr], k, seed)
        out = np.zeros((len(tr), len(self.te_levels)))
        for f in range(k):
            a, b = tr[fid != f], tr[fid == f]
            out[fid == f] = self.te_apply(self.te_fit(a), b).values
        return pd.DataFrame(out, columns=["te_" + n for n in self.te_levels])

    def build(self, tr, ap, seed=0, keep=False):
        """Return Xtr, Xap, cat_idx, info. tr/ap are integer row indices into X. keep=True adds to info the target-
        encoding tables fitted on all train rows, i.e. the tables applied to the apply rows (and to new listings);
        the train rows themselves get out-of-fold values (te_oof), not these tables."""
        tr, ap = np.asarray(tr), np.asarray(ap)
        te_tr = self.te_oof(tr, seed)
        t = self.te_fit(tr)
        Xtr = pd.concat([self.X.iloc[tr].reset_index(drop=True), te_tr], axis=1)
        Xap = pd.concat([self.X.iloc[ap].reset_index(drop=True), self.te_apply(t, ap)], axis=1)
        cat_idx = [Xtr.columns.get_loc(c) for c in CATS if c in Xtr.columns]
        info = {"n_features": Xtr.shape[1]}
        if keep:
            info["te_tables"] = t
        return Xtr, Xap, cat_idx, info
