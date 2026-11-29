#!/usr/bin/env python
"""Transfer model: LightGBM trained on the external tinixai listings (1.2 M rows) to predict log(price/m2) from
area, floors, rooms, frontage, road width, position (street / alley) and smoothed street / district encodings fitted
on the external data itself. Applied to our listings it gives one feature, `ext_model_z`, that conditions the
external price level on the house's own attributes (the medians in external_prices.py do not).

Output: data/processed/ext_model.csv (listing_uid, ext_model_z, ext_model_price_log); the booster (ext_model.txt),
its street / district encodings and metadata are saved next to it for the predictor.
"""
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from src.external.address import spatial_key  # noqa: E402
from src.model.data import PROC, load  # noqa: E402
from src.model.tables.external_prices import load_external, street_key  # noqa: E402

OUT = os.path.join(PROC, "ext_model.csv")
FRONT = {"mt": 0, "hem": 1, "na": 2}
M_S, M_D = 20.0, 20.0


def te_tables(d):
    g = float(d.z.mean())
    td = d.groupby("key_d").z.agg(["sum", "size"])
    td = ((td["sum"] + M_D * g) / (td["size"] + M_D)).to_dict()
    pd_ = d.key_d.map(td).fillna(g)
    ts = d[d.key_s.notna()].assign(p=pd_[d.key_s.notna()]).groupby("key_s").agg(s=("z", "sum"), n=("z", "size"), p=("p", "first"))
    ts_val = ((ts["s"] + M_S * ts["p"]) / (ts["n"] + M_S)).to_dict()
    ns = ts["n"].to_dict()
    return g, td, ts_val, ns


def apply_te(key_d, key_s, tabs):
    g, td, ts, ns = tabs
    te_d = pd.Series(key_d).map(td).fillna(g).values
    te_s = pd.Series(key_s).map(ts).values.astype(float)
    te_s = np.where(np.isnan(te_s), te_d, te_s)
    n_s = pd.Series(key_s).map(ns).fillna(0).values
    return te_d, te_s, n_s


def main():
    t0 = time.time()
    d = load_external().reset_index(drop=True)
    provs = {p: i for i, p in enumerate(sorted(d.prov.unique()))}
    X = pd.DataFrame({"log_area": d.log_area, "floors": d.floors, "beds": d.beds, "baths": d.baths, "frontw": d.frontw,
                      "roadw": d.roadw, "front": d.front.map(FRONT), "prov": d.prov.map(provs)})
    # out-of-fold encodings for the external rows themselves
    te_d, te_s, n_s = np.zeros(len(d)), np.zeros(len(d)), np.zeros(len(d))
    for tr, va in KFold(5, shuffle=True, random_state=0).split(d):
        tabs = te_tables(d.iloc[tr])
        te_d[va], te_s[va], n_s[va] = apply_te(d.key_d.values[va], d.key_s.values[va], tabs)
    X["te_d"], X["te_s"], X["n_s"] = te_d, te_s, n_s
    y = d.z.values
    rng = np.random.RandomState(0)
    hold = rng.rand(len(d)) < 0.05
    params = dict(n_estimators=3000, learning_rate=0.05, num_leaves=255, min_child_samples=50, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=12, verbose=-1, random_state=0)
    m = lgb.LGBMRegressor(**params).fit(X[~hold], y[~hold], eval_set=[(X[hold], y[hold])],
                                        callbacks=[lgb.early_stopping(100, verbose=False)])
    p = m.predict(X[hold])
    ape = np.abs(np.exp(p - y[hold]) - 1)
    print(f"external holdout ({hold.sum():,} rows): medAPE on price/m2 {np.median(ape)*100:.1f}%, best_iter {m.best_iteration_}, {time.time()-t0:.0f}s", flush=True)
    m = lgb.LGBMRegressor(**dict(params, n_estimators=int(m.best_iteration_ * 1.05))).fit(X, y)
    # our listings
    o = load()
    key_d = np.array([spatial_key(a, b) for a, b in zip(o.province, o.district_old)], dtype=object)
    key_s = np.where(o.street.notna(), pd.Series(key_d).fillna("").values + "|" + o.street.fillna("").map(street_key).values, None)
    te_d2, te_s2, n_s2 = apply_te(key_d, key_s, te_tables(d))
    Xo = pd.DataFrame({"log_area": np.log(o.land_area_m2.astype(float)), "floors": pd.to_numeric(o.num_floors, errors="coerce"),
                       "beds": pd.to_numeric(o.num_bedrooms, errors="coerce"), "baths": pd.to_numeric(o.num_toilets, errors="coerce"),
                       "frontw": pd.to_numeric(o.width_m, errors="coerce"), "roadw": pd.to_numeric(o.road_width_m, errors="coerce"),
                       "front": o.property_type.map({"Nhà mặt phố, mặt tiền": 0, "Nhà ngõ, hẻm": 1}).fillna(2),
                       "prov": o.province.map(provs).fillna(-1), "te_d": te_d2, "te_s": te_s2, "n_s": n_s2})
    z = m.predict(Xo)
    out = pd.DataFrame({"listing_uid": o.listing_uid, "ext_model_z": z, "ext_model_price_log": z + Xo.log_area.values})
    if os.path.exists(OUT):  # keep the table the reported results were computed with; report how far a refit drifts
        old = pd.read_csv(OUT).set_index("listing_uid").reindex(o.listing_uid.values)
        print(f"ext_model.csv exists: kept; refit differs by max {np.abs(old.ext_model_z.values - z).max():.4f}, "
              f"mean {np.abs(old.ext_model_z.values - z).mean():.4f} (log ppm2)")
        out.to_csv(OUT.replace(".csv", "_refit.csv"), index=False)
    else:
        out.to_csv(OUT, index=False)
    # the fitted booster and its encodings, for scoring new listings (predictor.py); not on Git (size)
    m.booster_.save_model(os.path.join(PROC, "ext_model.txt"))
    g, td, ts, ns = te_tables(d)
    pd.DataFrame({"key": list(td), "te_d": list(td.values())}).to_csv(os.path.join(PROC, "ext_model_te_district.csv"), index=False)
    pd.DataFrame({"key": list(ts), "te_s": list(ts.values()), "n_s": [ns[k] for k in ts]}).to_csv(os.path.join(PROC, "ext_model_te_street.csv"), index=False)
    with open(os.path.join(PROC, "ext_model_meta.json"), "w") as fh:
        json.dump(dict(global_mean=g, provinces=provs, front=FRONT, features=list(Xo.columns)), fh, ensure_ascii=False, indent=1)
    zo = np.log(o.price_vnd / o.land_area_m2)
    print(f"corr(ext_model_z, our log ppm2) = {np.corrcoef(z, zo)[0, 1]:.3f}; naive medAPE of ext_model_price on our rows "
          f"{np.median(np.abs(np.exp(out.ext_model_price_log - np.log(o.price_vnd)) - 1))*100:.1f}% ; written {OUT}")


if __name__ == "__main__":
    main()
