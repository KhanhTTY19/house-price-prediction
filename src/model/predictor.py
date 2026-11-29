#!/usr/bin/env python
"""Score new listings with the final model (round 2: 3 GBMs x 5 seeds, external price priors, coordinates).

Two steps:
    python src/model/predictor.py --build      # once: re-fit every transformation on the dev set exactly as
                                               # run_holdout did and save data/processed/predictor_bundle.joblib
    Predictor.load().predict(rows)             # rows: DataFrame with the raw listing fields (see FIELDS)

The estimators themselves come from data/processed/model_final_r3.joblib (written by run_holdout.py). The bundle
only holds the fitted transformations: category lists, target-encoding tables, TF-IDF + ridge + SVD, the dev
coordinates for the k-nearest-neighbour price, the external price tables and the transfer model's encodings.
"""
import argparse
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.neighbors import BallTree

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.clean.text_features import extract_bedrooms, extract_dims, extract_flags, extract_rent, extract_road_width, extract_toilets, prepare_text  # noqa: E402
from src.external.address import spatial_key  # noqa: E402
from src.model.data import PROC, QC, holdout, load  # noqa: E402
from src.model.drift import adjust_for_month  # noqa: E402
from src.model.extra import EARTH_KM, Pack2, build_mats2, load_ext, load_geo  # noqa: E402
from src.model.features import CATS, LOC, NATIVE_CATS, NUMS, TICKS, FeatureBuilder, base_table  # noqa: E402
from src.model.models import _as_category, _cat_strings  # noqa: E402
from src.model.run_compare import kind_of  # noqa: E402
from src.model.tables.external_prices import street_key  # noqa: E402
from src.model.text_model import TextFeature, prepare  # noqa: E402

BUNDLE = os.path.join(PROC, "predictor_bundle.joblib")
MODELS = os.path.join(PROC, "model_final_r3.joblib")
SEG = (3e9, 10e9)
SEG_NAMES = ["low", "mid", "high"]
LEGAL_LEVEL = {"Sổ hồng/ Sổ đỏ": 3, "Giấy tờ hợp lệ": 2, "Đang chờ sổ": 2, "Sổ chung / công chứng vi bằng": 1,
               "Giấy tờ viết tay": 1, "Không có sổ": 0}
FRONT = {"Nhà mặt phố, mặt tiền": "mt", "Nhà ngõ, hẻm": "hem"}
# raw fields a new listing may carry (everything else is derived or left missing)
FIELDS = ["province", "district_old", "ward", "street", "property_type", "land_area_m2", "usable_area_m2", "width_m",
          "length_m", "num_floors", "num_bedrooms", "num_toilets", "road_width_m", "direction", "legal_status",
          "furnishing_status", "source", "title", "description"] + TICKS


# ---------------------------------------------------------------------------------------------------------- build
def build(verbose=True):
    t0 = time.time()
    final = json.load(open(os.path.join(QC, "model_round2_final.json")))
    cfg = dict(final["feature_cfg"])
    df = load()
    dev, test = holdout(df)
    y = np.log(df.price_vnd.values.astype(float))
    groups = df.house_group_id.values
    X, keys, native, txt = base_table(df)
    texts = prepare(df)
    geo = load_geo(df)
    pack = Pack2(X, keys, native, y, groups, txt, texts, ext=load_ext(df), geo=geo)
    # the exact holdout matrices -> column order per model kind and the XGBoost category lists
    cols, cat_idx, xgb_cats = {}, {}, {}
    for kind in ["te", "native"]:
        Xtr, Xte, ci, _, _, _, _ = build_mats2(pack, dict(cfg, native=(kind == "native")), dev, test, 0)
        cols[kind], cat_idx[kind] = list(Xtr.columns), ci
        if kind == "te":
            Xa, _ = _as_category(Xtr, Xte, ci)
            xgb_cats = {c: list(Xa[c].cat.categories) for c in [Xtr.columns[i] for i in ci]}
    if verbose:
        print(f"holdout matrices rebuilt: {len(cols['te'])} / {len(cols['native'])} columns, {time.time()-t0:.0f}s", flush=True)
    # fitted pieces
    fb = FeatureBuilder(X, keys, native, y, groups, txt, te_levels=cfg["te_levels"], te_smooth=cfg["te_smooth"])
    te_tables = fb.te_fit(dev)
    te_tr = fb.te_oof(dev, 0)
    z = y - X["log_area"].values
    resid = z[dev] - te_tr["te_ward"].values
    tf = TextFeature(texts, groups, n_svd=20, seed=0)
    vec = tf._vec()
    A = vec.fit_transform(texts[dev])
    ridge = Ridge(alpha=tf.alpha).fit(A, resid)
    svd = TruncatedSVD(20, random_state=0).fit(A)
    categories = {c: list(pd.Categorical(df[c].astype("string")).categories) for c in CATS}
    ok = dev[~np.isnan(geo.lat.values[dev])]
    knn = dict(lat=geo.lat.values[ok], lon=geo.lon.values[ok], z=z[ok])
    ext_tabs = {k: pd.read_csv(os.path.join(PROC, f"ext_prior_{k}.csv")) for k in ["district", "street", "district_front", "street_front"]}
    meta = json.load(open(os.path.join(PROC, "ext_model_meta.json")))
    ext_model = dict(te_d=pd.read_csv(os.path.join(PROC, "ext_model_te_district.csv")).set_index("key").te_d.to_dict(),
                     te_s=pd.read_csv(os.path.join(PROC, "ext_model_te_street.csv")).set_index("key"), meta=meta,
                     booster_path=os.path.join(PROC, "ext_model.txt"))
    sim_cols = ["listing_uid", "source", "province", "district_old", "ward", "street", "property_type", "land_area_m2",
                "num_floors", "price_vnd", "title"]
    sim = df.iloc[dev][sim_cols].reset_index(drop=True)
    sim["lat"], sim["lon"] = geo.lat.values[dev], geo.lon.values[dev]
    bundle = dict(cfg=cfg, models=final["models"], cols=cols, cat_idx=cat_idx, xgb_cats=xgb_cats, te_tables=te_tables,
                  text=dict(vec=vec, ridge=ridge, svd=svd), categories=categories, knn=knn, centres=geo.attrs["centres"],
                  ext_tabs=ext_tabs, ext_model=ext_model, similar=sim, built=time.strftime("%Y-%m-%d %H:%M"))
    joblib.dump(bundle, BUNDLE, compress=3)
    if verbose:
        print(f"bundle written to {BUNDLE} in {time.time()-t0:.0f}s", flush=True)
    return bundle


# -------------------------------------------------------------------------------------------------------- predict
class Predictor:
    def __init__(self, bundle, models):
        self.b = bundle
        self.est = models["estimators"]
        self.qhat = models["qhat_cqr"]
        self.seeds = models["seeds"]
        self.models = bundle["models"]
        import lightgbm as lgb
        booster = os.path.join(PROC, "ext_model.txt")  # the bundle may come from another machine: resolve locally
        if not os.path.exists(booster):
            booster = bundle["ext_model"]["booster_path"]
        self.ext_booster = lgb.Booster(model_file=booster)
        k = bundle["knn"]
        self.tree = BallTree(np.radians(np.c_[k["lat"], k["lon"]]), metric="haversine")

    @classmethod
    def load(cls, bundle_path=BUNDLE, models_path=MODELS):
        return cls(joblib.load(bundle_path), joblib.load(models_path))

    # ---- raw fields -> the columns housing_merged.csv has ----------------------------------------------------
    def complete(self, rows):
        r = rows.copy()
        for c in FIELDS:
            if c not in r:
                r[c] = np.nan
        r["source"] = r.source.fillna("nhatot")
        r["ward_type"] = r.ward.map(lambda w: np.nan if pd.isna(w) else ("Phường" if str(w).startswith("Phường") else ("Đặc khu" if "Đặc khu" in str(w) else "Xã")))
        r["legal_level"] = r.legal_status.map(LEGAL_LEVEL)
        text = pd.Series([prepare_text(t, d) for t, d in zip(r.title, r.description)], index=r.index)
        flags = extract_flags(text)
        for c in flags.columns:
            r[c] = flags[c].values
        if "rental_income_vnd_month" not in r:
            r["rental_income_vnd_month"] = text.map(extract_rent)
        dims = [extract_dims(t, a) for t, a in zip(text, r.land_area_m2)]
        r["width_m"] = r.width_m.where(r.width_m.notna(), [d[0] if d else np.nan for d in dims])
        r["length_m"] = r.length_m.where(r.length_m.notna(), [d[1] if d else np.nan for d in dims])
        r["num_bedrooms"] = r.num_bedrooms.where(r.num_bedrooms.notna(), text.map(extract_bedrooms))
        r["num_toilets"] = r.num_toilets.where(r.num_toilets.notna(), text.map(extract_toilets))
        r["road_width_m"] = r.road_width_m.where(r.road_width_m.notna(), text.map(extract_road_width))
        return r

    # ---- the three feature blocks ------------------------------------------------------------------------------
    def _base(self, r):
        X = pd.DataFrame(index=r.index)
        X["log_area"] = np.log(pd.to_numeric(r.land_area_m2, errors="coerce").astype(float))
        for c in NUMS[1:]:
            v = pd.to_numeric(r[c], errors="coerce").astype(float)
            X[c] = np.log1p(v) if c in ("usable_area_m2", "rental_income_vnd_month") else v
            if c + "_na" in self.b["cols"]["te"]:
                X[c + "_na"] = v.isna().astype(int)
        X["ratio_usable_land"] = pd.to_numeric(r.usable_area_m2, errors="coerce").astype(float) / pd.to_numeric(r.land_area_m2, errors="coerce")
        for c in TICKS:
            X[c] = pd.to_numeric(r[c], errors="coerce").astype(float)
        for c in [c for c in self.b["cols"]["te"] if c.startswith("txt_") and not c.startswith(("txt_ridge", "txt_svd"))]:
            X[c] = pd.to_numeric(r[c], errors="coerce").astype(float)
        for c in CATS:
            X[c] = pd.Categorical(r[c].astype("string"), categories=self.b["categories"][c]).codes.astype(np.int16)
        return X

    def _te(self, r, X):
        keys = r[LOC].astype("string").fillna("NA").astype(str)
        nat = r[NATIVE_CATS].astype("string").fillna("NA").astype(str)
        fb = FeatureBuilder(X, keys, nat, np.zeros(len(r)), np.arange(len(r)), [], te_levels=self.b["cfg"]["te_levels"],
                            te_smooth=self.b["cfg"]["te_smooth"])
        te = fb.te_apply(self.b["te_tables"], np.arange(len(r)))
        te.index = r.index
        return te, nat

    def _text(self, r):
        t = prepare(r)
        B = self.b["text"]["vec"].transform(t)
        out = pd.DataFrame({"txt_ridge": self.b["text"]["ridge"].predict(B)}, index=r.index)
        S = self.b["text"]["svd"].transform(B)
        for j in range(S.shape[1]):
            out[f"txt_svd{j}"] = S[:, j]
        return out

    def _ext(self, r, X):
        tabs = self.b["ext_tabs"]
        key_d = pd.Series([spatial_key(a, b) for a, b in zip(r.province, r.district_old)], index=r.index)
        key_s = (key_d.fillna("") + "|" + r.street.fillna("").map(street_key)).where(r.street.notna())
        front = r.property_type.map(FRONT).fillna("na")
        o = pd.DataFrame(index=r.index)
        o = o.join(tabs["district"].set_index("key_d").reindex(key_d.values).set_index(r.index))
        o = o.join(tabs["street"].set_index("key_s").reindex(key_s.values).set_index(r.index))
        o = o.join(tabs["district_front"].set_index(["key_d", "front"]).reindex(list(zip(key_d, front))).set_index(r.index))
        o = o.join(tabs["street_front"].set_index(["key_s", "front"]).reindex(list(zip(key_s, front))).set_index(r.index))
        m = 5.0
        o["ext_s_shrunk"] = (o.ext_s_med.fillna(0) * o.ext_s_n.fillna(0) + m * o.ext_d_med) / (o.ext_s_n.fillna(0) + m)
        o["ext_s_premium"] = o.ext_s_med - o.ext_d_med
        o["ext_sf_shrunk"] = (o.ext_sf_med.fillna(0) * o.ext_sf_n.fillna(0) + m * o.ext_df_med) / (o.ext_sf_n.fillna(0) + m)
        # transfer model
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

    def _geo(self, r, X):
        g = load_geo(r.reset_index(drop=True), centres=self.b["centres"])
        g.index = r.index
        out = g[["lat", "lon", "dist_centre_km", "geo_level", "rot45_a", "rot45_b"] + [c for c in g.columns if c.startswith("extknn")]].copy()
        k = self.b["knn"]
        ok = g.lat.notna().values
        for kk in (10, 30):
            v, dk = np.full(len(r), np.nan), np.full(len(r), np.nan)
            if ok.any():
                dist, ind = self.tree.query(np.radians(g.loc[ok, ["lat", "lon"]].values), k=kk)
                v[ok] = np.median(k["z"][ind], 1)
                dk[ok] = dist.mean(1) * EARTH_KM
            out[f"knn{kk}_z"], out[f"knn{kk}_km"] = v, dk
        return out

    def features(self, rows):
        r = self.complete(rows)
        X = self._base(r)
        te, nat = self._te(r, X)
        parts = [X, te, self._text(r), self._ext(r, X), self._geo(r, X)]
        F = pd.concat(parts, axis=1)
        F = F.loc[:, ~F.columns.duplicated()]
        out = {}
        for kind in ["te", "native"]:
            cols = self.b["cols"][kind]
            frame = F.drop(columns=CATS).join(nat) if kind == "native" else F
            missing = [c for c in cols if c not in frame]
            if missing:
                raise KeyError(f"feature columns missing for kind {kind}: {missing[:10]}")
            out[kind] = frame[cols].reset_index(drop=True)
        return out, r

    def _predict_kind(self, model, frame):
        kind = kind_of(model)
        ci = self.b["cat_idx"][kind]
        if model.startswith("xgb"):
            Xc = frame.copy()
            for c, cats in self.b["xgb_cats"].items():
                v = pd.Series(Xc[c]).astype("Int64").mask(pd.Series(Xc[c]) < 0).values
                Xc[c] = pd.Categorical(v, categories=cats)
        elif model.startswith("cat"):
            Xc = _cat_strings(frame, ci)
        else:
            Xc = frame
        return Xc

    def predict(self, rows, target_month=None, n_similar=5):
        """rows: DataFrame of raw listing fields. Returns one row per listing: price, 80% interval, segment."""
        frames, r = self.features(rows)
        point, lo, hi = [], [], []
        for m in self.models:
            Xc = self._predict_kind(m, frames[kind_of(m)])
            for s in self.seeds:
                point.append(self.est[f"point_{m}_s{s}"].predict(Xc))
        xq = self._predict_kind("xgb", frames["te"])
        for s in self.seeds:
            lo.append(self.est[f"q0.1_xgb_s{s}"].predict(xq))
            hi.append(self.est[f"q0.9_xgb_s{s}"].predict(xq))
        p = np.mean(point, 0)
        lo, hi = np.mean(lo, 0) - self.qhat, np.mean(hi, 0) + self.qhat
        if target_month:
            p = adjust_for_month(p, r.province.values, target_month)
            lo = adjust_for_month(lo, r.province.values, target_month)
            hi = adjust_for_month(hi, r.province.values, target_month)
        seg = np.digitize(np.exp(p), SEG)
        out = pd.DataFrame({"pred_price_vnd": np.exp(p), "lo80_vnd": np.exp(lo), "hi80_vnd": np.exp(hi),
                            "segment": [SEG_NAMES[i] for i in seg], "pred_ppm2_vnd": np.exp(p) / pd.to_numeric(r.land_area_m2).values,
                            "geo_level": frames["te"]["geo_level"].values, "ext_street_n": frames["te"]["ext_s_n"].values})
        out["similar"] = [self.similar(r.iloc[i], frames["te"].iloc[i], n_similar) for i in range(len(r))]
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
        if pd.notna(feats["lat"]) and cand.lat.notna().any():
            from src.model.extra import haversine
            cand["km"] = haversine(cand.lat.values, cand.lon.values, feats["lat"], feats["lon"])
        else:
            cand["km"] = np.nan
        cand["area_ratio"] = np.abs(np.log(cand.land_area_m2 / float(row.land_area_m2)))
        cand = cand.sort_values(["km", "area_ratio"], na_position="last").head(n)
        return cand[["source", "ward", "street", "property_type", "land_area_m2", "num_floors", "price_vnd", "km", "title"]].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--demo", action="store_true", help="score three example listings")
    ap.add_argument("--check", type=int, default=0, help="score N held-out test rows and compare with run_holdout's predictions")
    a = ap.parse_args()
    if a.build:
        build()
    if a.demo or a.check:
        P = Predictor.load()
    if a.check:
        df = load()
        _, test = holdout(df)
        rows = df.iloc[test[:a.check]]
        ref = pd.read_csv(os.path.join(QC, "model_holdout_predictions_r3.csv")).set_index("listing_uid").reindex(rows.listing_uid.values)
        out = P.predict(rows[FIELDS + ["rental_income_vnd_month"]])
        d = np.log(out.pred_price_vnd.values) - ref.pred_log.values
        print(f"check on {len(rows)} test rows: max |log diff| vs run_holdout = {np.abs(d).max():.5f}, mean {np.abs(d).mean():.5f}")
        print(pd.DataFrame({"true": rows.price_vnd.values / 1e9, "holdout": np.exp(ref.pred_log.values) / 1e9,
                            "predictor": out.pred_price_vnd.values / 1e9}).round(3).head(10).to_string())
    if a.demo:
        ex = pd.DataFrame([
            dict(province="Hồ Chí Minh", district_old="Quận Gò Vấp", ward="Phường An Hội Đông", street="Thống Nhất", property_type="Nhà ngõ, hẻm",
                 land_area_m2=60, width_m=4, length_m=15, num_floors=3, num_bedrooms=3, num_toilets=3, legal_status="Sổ hồng/ Sổ đỏ",
                 title="Bán nhà hẻm xe hơi Thống Nhất, 4x15, 3 tầng, sổ hồng riêng",
                 description="Nhà 1 trệt 2 lầu, hẻm 6m xe hơi vào tận nhà, gần chợ và trường học, nội thất đầy đủ."),
            dict(province="Hà Nội", district_old="Quận Hà Đông", ward="Phường Hà Đông", street="Hà Trì", property_type="Nhà ngõ, hẻm",
                 land_area_m2=40, num_floors=5, num_bedrooms=4, num_toilets=4, legal_status="Sổ hồng/ Sổ đỏ",
                 title="Nhà Hà Trì 40m2 5 tầng ngõ ô tô", description="Nhà xây mới 5 tầng, ngõ ô tô tránh, kinh doanh tốt."),
            dict(province="Hồ Chí Minh", district_old="Quận 3", ward="Phường Nhiêu Lộc", street="Lê Văn Sỹ", property_type="Nhà mặt phố, mặt tiền",
                 land_area_m2=80, width_m=5, num_floors=4, legal_status="Sổ hồng/ Sổ đỏ",
                 title="Mặt tiền Lê Văn Sỹ 5x16 4 tầng", description="Mặt tiền kinh doanh sầm uất, 4 tầng, 80m2."),
        ])
        out = P.predict(ex)
        for i, o in out.iterrows():
            print(f"\n{ex.loc[i, 'title']}\n  price {o.pred_price_vnd/1e9:.2f} bn VND (80%: {o.lo80_vnd/1e9:.2f}-{o.hi80_vnd/1e9:.2f}), "
                  f"{o.pred_ppm2_vnd/1e6:.0f} M VND/m², segment {o.segment}, coordinate level {o.geo_level}, {o.ext_street_n:.0f} external listings on the street")
            print(o.similar.to_string(index=False)[:600] if len(o.similar) else "  (no similar listing)")


if __name__ == "__main__":
    main()
