#!/usr/bin/env python
"""Score new listings with the final S2 model (CatBoost-TE x 5 seeds, 111 features).

    python src/model/predictor.py --verify-artifacts  # the transfer-model files = the accepted no-shift set (SHA-256)
    python src/model/predictor.py --check-dev N       # no model, no test row: the serving state of a dev-only fit
                                                      # (made by run_holdout's own code) applied by the predictor to N
                                                      # held-out dev rows = build_mats of those rows (fails above 1e-9)
    python src/model/predictor.py --check N           # after final training: predictions of N test rows = run_holdout's
                                                      # (fails above 1e-6 in log price)
    python src/model/predictor.py --demo-eval         # after final training: test rows scored with the form's fields
    Predictor.load().predict(rows)                    # rows: DataFrame with the raw listing fields (see FIELDS)

Everything comes from ONE file, data/processed/model_final_s2.joblib, written by run_holdout.py: the 5 fitted models and
the serving state of the same fit (run_holdout.make_serving): the target-encoding tables fitted on all dev rows (the
training rows themselves used out-of-fold values), the fitted TF-IDF vectoriser + SVD, the category lists, the column
names / dtypes / categorical indices, the coordinate centres, the external key tables and the SHA-256 of the lookup files
read at scoring time (coordinate tables, transfer model). The predictor fits nothing: it applies these objects, refuses
to start if a lookup file differs from the one recorded, and refuses a feature matrix whose schema differs. Coordinates
of a new listing are BUILT from its address (extra.old_coords), exactly as for the training rows.
"""
import argparse
import hashlib
import os
import re
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.clean.text_features import extract_bedrooms, extract_dims, extract_flags, extract_road_width, extract_toilets, prepare_text  # noqa: E402
from src.external.address import spatial_key  # noqa: E402
from src.model.data import PROC, QC, ROOT, group_folds, holdout, load  # noqa: E402
from src.model.evaluate import metrics  # noqa: E402
from src.model.extra import BOOSTER, COORD_COLS, booster_text, haversine, load_geo, serving_lookups, sha256  # noqa: E402
from src.model.features import CATS, LOC, NUMS, TICKS, FeatureBuilder  # noqa: E402
from src.model.models_boosting import _cat_strings  # noqa: E402
from src.model.run_ablation import read_config  # noqa: E402
from src.model.run_holdout import MODEL_FILE, SEG, SEG_NAMES, final_matrices, make_serving  # noqa: E402
from src.model.tables.external_prices import street_key  # noqa: E402
from src.model.text_model import TextFeature, prepare  # noqa: E402

ARTIFACTS = os.path.join(PROC, "ext_model_artifacts.sha256")  # checksums of the accepted transfer-model set
TOL_FEATURES, TOL_PRED = 1e-9, 1e-6  # parity thresholds, fixed before the checks are run
LEGAL_LEVEL = {"Sổ hồng/ Sổ đỏ": 3, "Giấy tờ hợp lệ": 2, "Đang chờ sổ": 2, "Sổ chung / công chứng vi bằng": 1,
               "Giấy tờ viết tay": 1, "Không có sổ": 0}
FRONT = {"Nhà mặt phố, mặt tiền": "mt", "Nhà ngõ, hẻm": "hem"}
WARD_RE = re.compile(r"^(Phường|Xã|Đặc khu|Thị trấn)\s+(.+)$")  # unit type of the ward, as in notebooks/03_merge.ipynb
# raw fields a new listing may carry (everything else is derived or left missing)
FIELDS = ["province", "district_old", "ward", "street", "property_type", "land_area_m2", "usable_area_m2", "width_m",
          "length_m", "num_floors", "num_bedrooms", "num_toilets", "road_width_m", "direction", "legal_status",
          "furnishing_status", "source", "title", "description"] + TICKS
# what the demo form asks for (app.py); everything else is unknown for a listing typed in by hand
FORM = ["province", "district_old", "ward", "street", "property_type", "land_area_m2", "num_floors", "width_m",
        "num_bedrooms", "num_toilets", "road_width_m", "legal_status", "title", "description"]


# -------------------------------------------------------------------------------------------------------- predict
class Predictor:
    """bundle: the dict saved by run_holdout.py ({"estimators", "serving", ...}); estimators may be None (feature checks)."""

    def __init__(self, bundle, verify=True):
        self.b = bundle["serving"]
        self.m = bundle.get("estimators")
        if self.m is not None and bundle.get("columns") != self.b["cols"]:
            raise ValueError("the final models and the serving state have different feature columns")
        if verify:
            check_lookups(self.b)
        self.ext_booster = None
        if self.b.get("ext_model"):  # only a configuration with the transfer model needs the booster
            import lightgbm as lgb
            self.ext_booster = lgb.Booster(model_str=booster_text().decode())

    @classmethod
    def load(cls, path=MODEL_FILE):
        return cls(joblib.load(path))

    # ---- raw fields -> the columns housing_merged.csv has ----------------------------------------------------
    def complete(self, rows):
        r = rows.copy()
        for c in FIELDS:
            if c not in r:
                r[c] = np.nan
        r["source"] = r.source.fillna("nhatot")
        r["ward_type"] = r.ward.map(lambda w: m.group(1) if isinstance(w, str) and (m := WARD_RE.match(w)) else np.nan)
        r["legal_level"] = r.legal_status.map(LEGAL_LEVEL)
        text = pd.Series([prepare_text(t, d) for t, d in zip(r.title, r.description)], index=r.index)
        flags = extract_flags(text)
        for c in flags.columns:
            r[c] = flags[c].values
        # same rule as the cleaning notebooks (01 / 02, section 8.2): both sides from the text when both are empty;
        # one side only when the text's other side agrees with the known one within 0.3 m
        dims = [extract_dims(t, a) for t, a in zip(text, r.land_area_m2)]
        tw = pd.Series([d[0] for d in dims], index=r.index, dtype=float)
        tl = pd.Series([d[1] for d in dims], index=r.index, dtype=float)
        w = pd.to_numeric(r.width_m, errors="coerce").astype(float)
        ln = pd.to_numeric(r.length_m, errors="coerce").astype(float)
        both = w.isna() & ln.isna() & tw.notna()
        w_ok = w.notna() & ln.isna() & tl.notna() & ((tw - w).abs() <= 0.3)
        l_ok = ln.notna() & w.isna() & tw.notna() & ((tl - ln).abs() <= 0.3)
        r["width_m"] = w.where(~(both | l_ok), tw)
        r["length_m"] = ln.where(~(both | w_ok), tl)
        r["num_bedrooms"] = r.num_bedrooms.where(r.num_bedrooms.notna(), text.map(extract_bedrooms))
        r["num_toilets"] = r.num_toilets.where(r.num_toilets.notna(), text.map(extract_toilets))
        r["road_width_m"] = r.road_width_m.where(r.road_width_m.notna(), text.map(extract_road_width))
        return r

    # ---- feature blocks, in the order of extra.build_mats ------------------------------------------------------
    def _base(self, r):
        X = pd.DataFrame(index=r.index)
        X["log_area"] = np.log(pd.to_numeric(r.land_area_m2, errors="coerce").astype(float))
        for c in NUMS[1:]:
            v = pd.to_numeric(r[c], errors="coerce").astype(float)
            X[c] = np.log1p(v) if c == "usable_area_m2" else v
            if c + "_na" in self.b["cols"]:
                X[c + "_na"] = v.isna().astype(int)
        X["ratio_usable_land"] = pd.to_numeric(r.usable_area_m2, errors="coerce").astype(float) / pd.to_numeric(r.land_area_m2, errors="coerce")
        for c in TICKS:
            X[c] = pd.to_numeric(r[c], errors="coerce").astype(float)
        for c in [c for c in self.b["cols"] if c.startswith("txt_") and not c.startswith("txt_svd")]:
            X[c] = pd.to_numeric(r[c], errors="coerce").astype(float)
        for c in CATS:
            X[c] = pd.Categorical(r[c].astype("string"), categories=self.b["categories"][c]).codes.astype(np.int16)
        return X

    def _te(self, r, X):
        keys = r[LOC].astype("string").fillna("NA").astype(str)
        fb = FeatureBuilder(X, keys, np.zeros(len(r)), np.arange(len(r)), te_levels=self.b["cfg"]["te_levels"],
                            te_smooth=self.b["cfg"]["te_smooth"])
        te = fb.te_apply(self.b["te_inference_tables"], np.arange(len(r)))  # fitted on all dev rows, not refitted
        te.index = r.index
        return te

    def _text(self, r):
        if not self.b.get("text"):
            return pd.DataFrame(index=r.index)
        out = TextFeature.transform(self.b["text"]["vec"], self.b["text"]["svd"], prepare(r))  # the fitted objects
        out.index = r.index
        return out

    def _ext(self, r, X):
        tabs = self.b["ext_tabs"]
        if not tabs:
            return pd.DataFrame(index=r.index)
        key_d = pd.Series([spatial_key(a, b) for a, b in zip(r.province, r.district_old)], index=r.index)
        key_s = (key_d.fillna("") + "|" + r.street.fillna("").map(street_key)).where(r.street.notna())
        front = r.property_type.map(FRONT).fillna("na")
        o = pd.DataFrame(index=r.index)
        o = o.join(tabs["district"].set_index("key_d").reindex(key_d.values).set_index(r.index))
        o = o.join(tabs["street"].set_index("key_s").reindex(key_s.values).set_index(r.index))
        o = o.join(tabs["district_front"].set_index(["key_d", "front"]).reindex(list(zip(key_d, front))).set_index(r.index))
        o = o.join(tabs["street_front"].set_index(["key_s", "front"]).reindex(list(zip(key_s, front))).set_index(r.index))
        m = 5.0  # same shrinkage as tables/external_prices.py
        o["ext_s_shrunk"] = (o.ext_s_med.fillna(0) * o.ext_s_n.fillna(0) + m * o.ext_d_med) / (o.ext_s_n.fillna(0) + m)
        o["ext_s_premium"] = o.ext_s_med - o.ext_d_med
        o["ext_sf_shrunk"] = (o.ext_sf_med.fillna(0) * o.ext_sf_n.fillna(0) + m * o.ext_df_med) / (o.ext_sf_n.fillna(0) + m)
        # float64 as in training (ext_prior.csv has missing values there); a batch whose keys all match would otherwise
        # keep the listing counts as int64 and be refused by the dtype check (same values)
        o = o.astype("float64")
        if self.ext_booster is None:
            return o
        em = self.b["ext_model"]
        g = em["meta"]["global_mean"]
        te_d = key_d.map(em["te_d"]).fillna(g).values
        te_s = key_s.map(em["te_s"].te_s).values.astype(float)
        te_s = np.where(np.isnan(te_s), te_d, te_s)
        n_s = key_s.map(em["te_s"].n_s).fillna(0).values
        Xe = pd.DataFrame({"log_area": X.log_area.values, "floors": pd.to_numeric(r.num_floors, errors="coerce"),
                           "beds": pd.to_numeric(r.num_bedrooms, errors="coerce"), "baths": pd.to_numeric(r.num_toilets, errors="coerce"),
                           "frontw": pd.to_numeric(r.width_m, errors="coerce"), "roadw": pd.to_numeric(r.road_width_m, errors="coerce"),
                           "front": front.map(em["meta"]["front"]).fillna(2), "prov": r.province.map(em["meta"]["provinces"]).fillna(-1),
                           "te_d": te_d, "te_s": te_s, "n_s": n_s}, index=r.index)[em["meta"]["features"]]
        o["ext_model_z"] = self.ext_booster.predict(Xe.values)
        o["ext_model_price_log"] = o.ext_model_z + X.log_area.values
        return o

    def _geo(self, r):
        if not self.b["cfg"].get("geo"):
            return pd.DataFrame(index=r.index)
        g = load_geo(r.reset_index(drop=True), centres=self.b["centres"], source="old")[COORD_COLS]
        g.index = r.index
        return g

    def features(self, rows):
        """(111-column matrix in the model's order, completed rows)."""
        r = self.complete(rows)
        X = self._base(r)
        F = pd.concat([X, self._te(r, X), self._text(r), self._ext(r, X), self._geo(r)], axis=1)
        missing = [c for c in self.b["cols"] if c not in F]
        if missing:
            raise KeyError(f"feature columns missing: {missing[:10]}")
        F = F[self.b["cols"]].reset_index(drop=True)
        bad = [(c, str(t), w) for c, t, w in zip(F.columns, F.dtypes, self.b["dtypes"]) if str(t) != w]
        if bad:
            raise TypeError(f"feature dtypes differ from the final model's: {bad[:5]}")
        return F, r

    def predict(self, rows, n_similar=5):
        """rows: DataFrame of raw listing fields. Returns one row per listing: price, price per m2, segment."""
        F, r = self.features(rows)
        Xc = _cat_strings(F, self.b["cat_idx"])
        p = np.mean([est.predict(Xc) for est in self.m.values()], 0)
        out = pd.DataFrame({"pred_price_vnd": np.exp(p), "segment": [SEG_NAMES[i] for i in np.digitize(np.exp(p), SEG)],
                            "pred_ppm2_vnd": np.exp(p) / pd.to_numeric(r.land_area_m2).values,
                            "geo_level": F["geo_level"].values if "geo_level" in F else np.nan,
                            "ext_street_n": F["ext_s_n"].values if "ext_s_n" in F else np.nan})
        out["similar"] = [self.similar(r.iloc[i], F.iloc[i], n_similar) for i in range(len(r))] if n_similar else None
        return out

    def similar(self, row, feats, n=5):
        """Nearest dev listings: same district, same property type, closest by distance then by area."""
        s = self.b["similar"]
        cand = s[(s.province == row.province) & (s.district_old == row.district_old) & (s.property_type == row.property_type)]
        if cand.empty:
            cand = s[(s.province == row.province) & (s.district_old == row.district_old)]
        if cand.empty:
            return cand
        cand = cand.copy()
        if "lat" in feats and pd.notna(feats["lat"]) and cand.lat.notna().any():
            cand["km"] = haversine(cand.lat.values, cand.lon.values, feats["lat"], feats["lon"])
        else:
            cand["km"] = np.nan
        cand["area_ratio"] = np.abs(np.log(cand.land_area_m2 / float(row.land_area_m2)))
        cand = cand.sort_values(["km", "area_ratio"], na_position="last").head(n)
        return cand[["source", "ward", "street", "property_type", "land_area_m2", "num_floors", "price_vnd", "km", "title"]].reset_index(drop=True)


def parity(ref, got):
    """Largest absolute difference per column between two matrices with the same columns (NaN = NaN)."""
    if list(ref.columns) != list(got.columns):
        raise ValueError("column names / order differ")
    a, b = ref.values.astype(float), got.values.astype(float)
    if not (np.isnan(a) == np.isnan(b)).all():
        raise ValueError("missing values differ")
    return float(np.nanmax(np.abs(a - b))) if a.size else 0.0


def assert_feature_parity(ref, got, tol=TOL_FEATURES):
    """Fails (AssertionError) unless names, order, dtypes, missing values and values (within tol) agree."""
    if [str(t) for t in ref.dtypes] != [str(t) for t in got.dtypes]:
        raise AssertionError("feature dtypes differ")
    d = parity(ref, got)
    if not d <= tol:
        raise AssertionError(f"feature parity {d:.3g} > {tol:g}")
    return d


def check_lookups(serving):
    """The lookup files on disk = those recorded with the final model (SHA-256); raises ValueError otherwise."""
    now = serving_lookups(serving["cfg"])
    bad = [k for k, v in serving["lookups"].items() if now.get(k) != v]
    if bad:
        raise ValueError(f"lookup files differ from those of the final model (or are missing): {bad}")


def check_artifacts(path=ARTIFACTS):
    """The transfer-model files = the accepted no-shift set listed in ext_model_artifacts.sha256. The booster line is
    checked on its text (ext_model.txt or the gzip copy), the .gz line only when that file is present."""
    bad = []
    for line in open(path):
        want, name = line.split()
        f = os.path.join(PROC, name)
        if name == os.path.basename(BOOSTER):
            got = hashlib.sha256(booster_text()).hexdigest()
        elif name.endswith(".gz") and not os.path.exists(f):
            continue
        else:
            got = sha256(f)
        if got != want:
            bad.append(name)
    if bad:
        raise ValueError(f"transfer-model artifacts differ from the accepted set: {bad}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-artifacts", action="store_true", help="check the transfer-model files against their SHA-256")
    ap.add_argument("--check-dev", type=int, default=0, help="feature parity on N dev rows (fold 0 of seed 0 held out)")
    ap.add_argument("--check", type=int, default=0, help="score N test rows and compare with run_holdout's predictions")
    ap.add_argument("--demo-eval", action="store_true", help="score all test rows with the demo form's fields only")
    a = ap.parse_args()
    cfg = read_config()["features"]
    if a.verify_artifacts or a.check_dev:
        check_artifacts()
        print(f"transfer-model artifacts = {os.path.relpath(ARTIFACTS, ROOT)}")
    if a.check_dev:
        df = load()
        dev, _ = holdout(df)
        fid = group_folds(df.split_group.values[dev], 5, 0)
        fit_idx, app_idx = dev[fid != 0], dev[fid == 0][:a.check_dev]
        Xfit, ref, ci, _, pack, state = final_matrices(df, fit_idx, app_idx, cfg)  # run_holdout's code, dev rows only
        P = Predictor(dict(serving=make_serving(df, fit_idx, cfg, Xfit, ci, pack, state), estimators=None))
        got, _ = P.features(df.iloc[app_idx][FIELDS])
        d = assert_feature_parity(ref, got)
        print(f"dev feature parity on {len(app_idx)} rows, {got.shape[1]} columns: max |diff| = {d:.3g} <= {TOL_FEATURES:g}: OK")
    if a.check or a.demo_eval:
        P = Predictor.load()
        df = load()
        _, test = holdout(df)
        ref = pd.read_csv(os.path.join(QC, "s2", "final_test", "test_predictions.csv")).set_index("listing_uid")
    if a.check:
        rows = df.iloc[test[:a.check]]
        out = P.predict(rows[FIELDS], n_similar=0)
        d = float(np.abs(np.log(out.pred_price_vnd.values) - ref.pred_log.reindex(rows.listing_uid.values).values).max())
        if not d <= TOL_PRED:
            raise AssertionError(f"prediction parity {d:.3g} > {TOL_PRED:g} on {len(rows)} test rows")
        print(f"check on {len(rows)} test rows: max |log diff| vs run_holdout = {d:.3g} <= {TOL_PRED:g}: OK")
    if a.demo_eval:
        rows = df.iloc[test].reset_index(drop=True)
        y = np.log(rows.price_vnd.values.astype(float))
        res = []
        for name, cols in {"all fields": FIELDS, "demo form fields only": FORM}.items():
            m = metrics(y, np.log(P.predict(rows[cols], n_similar=0).pred_price_vnd.values))
            res.append(dict(condition=name, n_test=len(rows), **m))
            print(f"{name}: medAPE {m['medAPE']*100:.2f}% | within 20% {m['within20']*100:.1f}% | R2 {m['R2']:.4f}")
        pd.DataFrame(res).to_csv(os.path.join(QC, "s2", "final_test", "demo_eval.csv"), index=False)


if __name__ == "__main__":
    main()
