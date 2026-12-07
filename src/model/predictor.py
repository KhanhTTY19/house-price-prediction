#!/usr/bin/env python
"""Score new listings with the final model (the models of qc/model_round2_final.json x 5 seeds; in round 3 CatBoost
with target encoding only), with the external price priors and the coordinates.

Two steps:
    python src/model/predictor.py --build      # once: re-fit every transformation on the dev set exactly as
                                               # run_holdout did and save data/processed/predictor_bundle.joblib
    Predictor.load().predict(rows)             # rows: DataFrame with the raw listing fields (see FIELDS)

The estimators themselves come from data/processed/model_final_r3.joblib (written by run_holdout.py). The bundle
only holds the fitted transformations: category lists, target-encoding tables, TF-IDF + ridge + SVD, the dev
coordinates for the k-nearest-neighbour price, the external price tables and the transfer model's encodings.

Coordinates of a new listing: with the round-3 choice (the coordinates built from the address, source "old") they
always come from the address, exactly as for the training rows, and typed coordinates are not used. With a source
that uses the listing's own coordinates, `latitude` / `longitude` are used when given, otherwise derived from the
address with the rule chosen on the dev set (run_diagnostics.py, part demo_geo). `--demo-eval` scores the test rows
under the demo's own conditions (only the form's fields).

`--check N` must report a zero difference against run_holdout's predictions: the features are computed by the same
rules (the k-nearest-neighbour query and the dimension rule of the cleaning notebooks are mirrored here).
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
from src.model.evaluate import metrics  # noqa: E402
from src.model.extra import (EARTH_KM, GEO_COLS, Pack2, build_mats2, finish_geo, geo_for_cfg, geo_source_of, load_aux,  # noqa: E402
                              load_ext, load_geo)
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
# what the demo form asks for (app.py); everything else is unknown for a listing typed in by hand
FORM = ["province", "district_old", "ward", "street", "property_type", "land_area_m2", "num_floors", "width_m",
        "num_bedrooms", "num_toilets", "road_width_m", "legal_status", "title", "description"]


def _addr_keys(r):
    p, d_, w, st = (r.province.astype(str), r.district_old.astype(str), r.ward.fillna("").astype(str), r.street.fillna("").astype(str))
    return {"ws": (p + "|" + d_ + "|" + w + "|" + st).values, "ds": (p + "|" + d_ + "|" + st).values,
            "w": (p + "|" + d_ + "|" + w).values, "d": (p + "|" + d_).values}


# ---------------------------------------------------------------------------------------------------------- build
def build(verbose=True):
    t0 = time.time()
    final = json.load(open(os.path.join(QC, "model_round2_final.json")))
    cfg = dict(final["feature_cfg"])
    src = geo_source_of(cfg)
    df = load()
    dev, test = holdout(df)
    y = np.log(df.price_vnd.values.astype(float))
    groups = df.split_group.values
    X, keys, native, txt = base_table(df)
    texts = prepare(df)
    geo = geo_for_cfg(df, cfg) or {}
    pack = Pack2(X, keys, native, y, groups, txt, texts, ext=load_ext(df) if cfg.get("ext") else None, geo=geo or None, aux=load_aux(df))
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
    knn, centres = {}, {}
    for nm, g in geo.items():
        ok = dev[~np.isnan(g.lat.values[dev])]
        knn[nm] = dict(lat=g.lat.values[ok], lon=g.lon.values[ok], z=z[ok])
        centres[nm] = g.attrs["centres"]
    # address -> coordinate tables for listings without coordinates (median own coordinate of the dev listings)
    addr = {}
    own = [nm for nm in geo if nm != "old"]
    if own:
        ref = geo["new_fb"] if "new_fb" in geo else geo[own[0]]
        k = _addr_keys(df.iloc[dev])
        okr = np.isfinite(ref.lat.values[dev])
        has_st = df.street.notna().values[dev]
        for lvl in ["ws", "ds", "w", "d"]:
            m = okr & (has_st if lvl in ("ws", "ds") else True)
            addr[lvl] = (pd.DataFrame({"k": k[lvl][m], "lat": ref.lat.values[dev][m], "lon": ref.lon.values[dev][m]})
                         .groupby("k")[["lat", "lon"]].median())
    rule_path = os.path.join(QC, "model_diag_demo_geo.csv")
    rule = "dev_median"
    if os.path.exists(rule_path):
        rd = pd.read_csv(rule_path)
        rd = rd[rd.rule.isin(["dev_median", "old"])]
        if len(rd):
            rule = rd.groupby("rule").medAPE.mean().idxmin()
    ext_tabs = {k: pd.read_csv(os.path.join(PROC, f"ext_prior_{k}.csv")) for k in ["district", "street", "district_front", "street_front"]}
    meta = json.load(open(os.path.join(PROC, "ext_model_meta.json")))
    ext_model = dict(te_d=pd.read_csv(os.path.join(PROC, "ext_model_te_district.csv")).set_index("key").te_d.to_dict(),
                     te_s=pd.read_csv(os.path.join(PROC, "ext_model_te_street.csv")).set_index("key"), meta=meta,
                     booster_path=os.path.join(PROC, "ext_model.txt"))
    sim_cols = ["listing_uid", "source", "province", "district_old", "ward", "street", "property_type", "land_area_m2",
                "num_floors", "price_vnd", "title"]
    sim = df.iloc[dev][sim_cols].reset_index(drop=True)
    gsim = geo.get("new_fb", geo.get(src)) if geo else None
    sim["lat"] = gsim.lat.values[dev] if gsim is not None else np.nan
    sim["lon"] = gsim.lon.values[dev] if gsim is not None else np.nan
    bundle = dict(cfg=cfg, models=final["models"], tuned_model=final.get("tuned_model", "xgb"), cols=cols, cat_idx=cat_idx,
                  xgb_cats=xgb_cats, te_tables=te_tables, text=dict(vec=vec, ridge=ridge, svd=svd), categories=categories,
                  geo_src=src, knn=knn, centres=centres, addr=addr, address_rule=rule,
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
        self.trees = {nm: BallTree(np.radians(np.c_[k["lat"], k["lon"]]), metric="haversine") for nm, k in bundle["knn"].items()}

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

    def _own_coords(self, r, old):
        """Own-coordinate table for new rows: typed coordinates, else the address rule chosen on the dev set."""
        n = len(r)
        lat = pd.to_numeric(r["latitude"], errors="coerce").values if "latitude" in r else np.full(n, np.nan)
        lon = pd.to_numeric(r["longitude"], errors="coerce").values if "longitude" in r else np.full(n, np.nan)
        level = np.where(np.isfinite(lat), 0, 5)
        src = np.where(np.isfinite(lat), "typed", "none").astype(object)
        todo = ~np.isfinite(lat)
        if todo.any():
            if self.b["address_rule"] == "old":
                steps = [("old", 0)]
            else:
                steps = [("ws", 0), ("ds", 0), ("old_street", 1), ("w", 2), ("d", 3)]
            k = _addr_keys(r)
            for name, lv in steps:
                t = ~np.isfinite(lat)
                if not t.any():
                    break
                if name.startswith("old"):
                    ok = t & np.isfinite(old.lat.values) & ((old.geo_level.values <= 1) if name == "old_street" else True)
                    lat[ok], lon[ok] = old.lat.values[ok], old.lon.values[ok]
                    level[ok] = old.geo_level.values[ok] if name == "old" else lv
                else:
                    hit = self.b["addr"][name].reindex(k[name])
                    ok = t & hit.lat.notna().values & (r.street.notna().values if name in ("ws", "ds") else True)
                    lat[ok], lon[ok], level[ok] = hit.lat.values[ok], hit.lon.values[ok], lv
                src[ok] = "address_" + name
        return pd.DataFrame({"lat": lat, "lon": lon, "geo_level": level.astype(int), "geo_src": src})

    def _geo(self, r, X):
        src = self.b["geo_src"]
        if src is None:
            return pd.DataFrame(index=r.index)
        rr = r.reset_index(drop=True)
        old = load_geo(rr, centres=self.b["centres"].get("old"), source="old")
        parts = [("new_fb", ""), ("old", "_old")] if src == "both" else [(src, "")]
        outs = []
        for nm, suf in parts:
            g = old if nm == "old" else finish_geo(self._own_coords(rr, old), rr, self.b["centres"][nm])
            cols = ["lat", "lon", "dist_centre_km", "rot45_a", "rot45_b", "geo_level"] + [c for c in g.columns if c.startswith("extknn")]
            out = g[cols].copy()
            if self.b["cfg"].get("knn"):
                k = self.b["knn"][nm]
                ok = g.lat.notna().values
                # one query with the largest k, then the first k neighbours, exactly as extra.knn_feature does:
                # street-centroid coordinates give many equidistant dev listings, and BallTree breaks such ties
                # differently for different k, so separate queries would pick other neighbours than in training
                ks = list(self.b["cfg"]["knn"])
                kmax = min(max(ks), len(k["z"]))
                if ok.any():
                    dist, ind = self.trees[nm].query(np.radians(g.loc[ok, ["lat", "lon"]].values), k=kmax)
                for kk in ks:
                    kk_ = min(kk, kmax)
                    v, dk = np.full(len(rr), np.nan), np.full(len(rr), np.nan)
                    if ok.any():
                        v[ok] = np.median(k["z"][ind[:, :kk_]], 1)
                        dk[ok] = dist[:, :kk_].mean(1) * EARTH_KM
                    out[f"knn{kk}_z"], out[f"knn{kk}_km"] = v, dk
            outs.append(out.add_suffix(suf))
        res = pd.concat(outs, axis=1)
        res.index = r.index
        return res

    def _aux(self, r):
        return pd.DataFrame({c: pd.to_numeric(r[c], errors="coerce").astype(float) if c in r else np.nan
                             for c in ["is_company_ad", "poster_is_business"]}, index=r.index)

    def features(self, rows):
        r = self.complete(rows)
        X = self._base(r)
        te, nat = self._te(r, X)
        parts = [X, te, self._text(r), self._ext(r, X), self._geo(r, X), self._aux(r)]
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
        tm = self.b.get("tuned_model", "xgb")
        xq = self._predict_kind(tm, frames[kind_of(tm)])
        for s in self.seeds:
            lo.append(self.est[f"q0.1_{tm}_s{s}"].predict(xq))
            hi.append(self.est[f"q0.9_{tm}_s{s}"].predict(xq))
        p = np.mean(point, 0)
        lo, hi = np.mean(lo, 0) - self.qhat, np.mean(hi, 0) + self.qhat
        if target_month:
            p = adjust_for_month(p, r.province.values, target_month)
            lo = adjust_for_month(lo, r.province.values, target_month)
            hi = adjust_for_month(hi, r.province.values, target_month)
        seg = np.digitize(np.exp(p), SEG)
        out = pd.DataFrame({"pred_price_vnd": np.exp(p), "lo80_vnd": np.exp(lo), "hi80_vnd": np.exp(hi),
                            "segment": [SEG_NAMES[i] for i in seg], "pred_ppm2_vnd": np.exp(p) / pd.to_numeric(r.land_area_m2).values,
                            "geo_level": frames["te"]["geo_level"].values if "geo_level" in frames["te"] else np.nan,
                            "ext_street_n": frames["te"]["ext_s_n"].values if "ext_s_n" in frames["te"] else np.nan})
        out["similar"] = [self.similar(r.iloc[i], frames["te"].iloc[i], n_similar) for i in range(len(r))] if n_similar else None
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
    ap.add_argument("--demo-eval", action="store_true", help="score all test rows under the demo's conditions")
    a = ap.parse_args()
    if a.build:
        build()
    if a.demo or a.check or a.demo_eval:
        P = Predictor.load()
    if a.demo_eval:
        df = load()
        _, test = holdout(df)
        rows = df.iloc[test].reset_index(drop=True)
        y = np.log(rows.price_vnd.values.astype(float))
        geo_cols = ["latitude", "longitude"]
        conds = {"all fields, listing's own coordinates (test condition)": FIELDS + ["rental_income_vnd_month"] + geo_cols,
                 "all fields, coordinates from the address only": FIELDS + ["rental_income_vnd_month"],
                 "demo form fields, coordinates typed in": FORM + geo_cols,
                 "demo form fields, coordinates from the address only (default demo use)": FORM}
        res = []
        for name, cols in conds.items():
            out = P.predict(rows[[c for c in cols if c in rows]], n_similar=0)
            m = metrics(y, np.log(out.pred_price_vnd.values))
            cov = float(np.mean((y >= np.log(out.lo80_vnd.values)) & (y <= np.log(out.hi80_vnd.values))))
            res.append(dict(condition=name, n_test=len(rows), interval80_coverage=cov, **m))
            print(f"{name}: medAPE {m['medAPE']*100:.2f}% | within 20% {m['within20']*100:.1f}% | R2 {m['R2']:.4f} | 80% coverage {cov*100:.1f}%", flush=True)
        pd.DataFrame(res).to_csv(os.path.join(QC, "model_demo_eval.csv"), index=False)
    if a.check:
        df = load()
        _, test = holdout(df)
        rows = df.iloc[test[:a.check]]
        ref = pd.read_csv(os.path.join(QC, "model_holdout_predictions_r3.csv")).set_index("listing_uid").reindex(rows.listing_uid.values)
        out = P.predict(rows[FIELDS + ["rental_income_vnd_month", "latitude", "longitude"]], n_similar=0)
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
