"""Feature construction.

Everything that learns from the target (target encoding of location, selection of txt_* flags) is fitted on the
train rows of the fold at hand; train rows get out-of-fold encodings so a row never sees its own price through
the encoding. The unsupervised part (log transforms, missing indicators, categorical codes) is computed once on
all rows, which is safe because it does not look at the price.
"""
import numpy as np
import pandas as pd

from .data import group_folds

NUMS = ["land_area_m2", "usable_area_m2", "width_m", "length_m", "num_floors", "num_bedrooms", "num_toilets",
        "road_width_m", "rental_income_vnd_month"]
CATS = ["property_type", "direction", "legal_status", "legal_level", "furnishing_status", "source", "province", "ward_type"]
TICKS = ["has_dining_room", "has_kitchen", "has_rooftop", "has_parking", "alley_car_accessible", "shape_wide_back",
         "shape_narrow_back", "planning_affected", "no_completion_permit", "dilapidated", "land_not_converted",
         "other_condition"]
# raw string columns used as keys for target encoding, or fed directly to CatBoost as categorical features
LOC = ["province", "district_old", "ward", "property_type", "street"]
NATIVE_CATS = ["province", "district_old", "ward", "property_type", "direction", "legal_status", "furnishing_status",
               "source", "ward_type"]

# target-encoding levels: name -> (key columns, parent level used as shrinkage prior)
TE_LEVELS = {
    "province": (["province"], None),
    "district": (["province", "district_old"], "province"),
    "ward": (["province", "district_old", "ward"], "district"),
    "district_type": (["province", "district_old", "property_type"], "district"),
    "ward_type": (["province", "district_old", "ward", "property_type"], "ward"),
    # street-level encodings (heavily shrunk towards the ward / district value; streets have few listings)
    "street": (["province", "district_old", "ward", "street"], "ward"),
    "street_d": (["province", "district_old", "street"], "district"),
}
DEFAULT_TE = ["province", "district", "ward"]


def base_table(df):
    """Unsupervised features for all rows. Returns (X, keys, native, txt_cols)."""
    X = pd.DataFrame(index=df.index)
    X["log_area"] = np.log(df.land_area_m2.astype(float))
    for c in NUMS[1:]:
        v = pd.to_numeric(df[c], errors="coerce").astype(float)
        X[c] = np.log1p(v) if c in ("usable_area_m2", "rental_income_vnd_month") else v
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
    native = df[NATIVE_CATS].astype("string").fillna("NA").astype(str)
    return X, keys, native, txt


class FeatureBuilder:
    """Builds train / apply matrices for one fold.

    X, keys, native: outputs of base_table (all rows). y_log: log price for all rows (only train rows are read).
    groups: split_group for all rows (made by src/clean/house_groups.py; out-of-fold encodings inside the train part).
    """

    def __init__(self, X, keys, native, y_log, groups, txt_cols, te_levels=None, te_smooth=10.0,
                 txt_select="all", txt_t=4.0, native_cats=False, drop=()):
        self.X, self.native, self.txt_cols = X, native, list(txt_cols)
        self.y = np.asarray(y_log, dtype=float)
        self.z = self.y - X["log_area"].values  # log(price per m2): what the location encoding predicts
        self.groups = np.asarray(groups)
        self.te_levels = list(te_levels or DEFAULT_TE)
        # one smoothing constant, or a dict per level (e.g. stronger shrinkage for streets)
        self._m = dict(te_smooth) if isinstance(te_smooth, dict) else {}
        self.m = float(te_smooth) if not isinstance(te_smooth, dict) else float(te_smooth.get("default", 10.0))
        self.txt_select, self.txt_t = txt_select, txt_t
        self.native_cats = native_cats
        self.drop = list(drop)
        self._keys = {}
        for name, (cols, _) in TE_LEVELS.items():
            k = keys[cols[0]].values.astype(str)
            for c in cols[1:]:
                k = np.char.add(np.char.add(k, "|"), keys[c].values.astype(str))
            self._keys[name] = k

    # ---- target encoding -------------------------------------------------------------------------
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

    # ---- txt flag selection on train only (rule D41: keep |t| >= 4 in a residual regression) ------
    def select_txt(self, tr, te_tr):
        if not self.txt_cols:
            return []
        z = self.z[tr]
        te_col = te_tr["te_district"].values if "te_district" in te_tr else te_tr.iloc[:, -1].values
        A = np.c_[np.ones(len(tr)), te_col, self.X["log_area"].values[tr], self.X.iloc[tr][self.txt_cols].fillna(0).values]
        beta, *_ = np.linalg.lstsq(A, z, rcond=None)
        r = z - A @ beta
        s2 = (r @ r) / max(len(z) - A.shape[1], 1)
        se = np.sqrt(np.diag(s2 * np.linalg.pinv(A.T @ A)))
        t = beta / np.where(se > 0, se, np.inf)
        tt = t[-len(self.txt_cols):]
        return [c for c, v in zip(self.txt_cols, tt) if abs(v) >= self.txt_t]

    # ---- public --------------------------------------------------------------------------------
    def build(self, tr, ap, seed=0):
        """Return Xtr, Xap, cat_idx, info. tr/ap are integer row indices into X."""
        tr, ap = np.asarray(tr), np.asarray(ap)
        te_tr = self.te_oof(tr, seed)
        if self.native_cats:
            Xtr = pd.concat([self.X.iloc[tr].drop(columns=CATS).reset_index(drop=True),
                             self.native.iloc[tr].reset_index(drop=True)], axis=1)
            Xap = pd.concat([self.X.iloc[ap].drop(columns=CATS).reset_index(drop=True),
                             self.native.iloc[ap].reset_index(drop=True)], axis=1)
            cat_cols = NATIVE_CATS
        else:
            t = self.te_fit(tr)
            Xtr = pd.concat([self.X.iloc[tr].reset_index(drop=True), te_tr], axis=1)
            Xap = pd.concat([self.X.iloc[ap].reset_index(drop=True), self.te_apply(t, ap)], axis=1)
            cat_cols = CATS
        kept = list(self.txt_cols)
        if self.txt_select == "train":
            kept = self.select_txt(tr, te_tr)
            dropped = [c for c in self.txt_cols if c not in kept]
            Xtr, Xap = Xtr.drop(columns=dropped), Xap.drop(columns=dropped)
        if self.drop:
            d = [c for c in self.drop if c in Xtr.columns]
            Xtr, Xap = Xtr.drop(columns=d), Xap.drop(columns=d)
        cat_idx = [Xtr.columns.get_loc(c) for c in cat_cols if c in Xtr.columns]
        return Xtr, Xap, cat_idx, {"txt_kept": kept, "n_features": Xtr.shape[1]}
