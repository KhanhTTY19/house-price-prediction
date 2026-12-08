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
from src.model.data import PROC, holdout, load  # noqa: E402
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
    y = d.z.values
    # audit C-02: the early-stopping rows are split off BEFORE any target-based encoding. The encodings of the fit rows
    # are out-of-fold inside the fit rows; the early-stopping rows get the tables fitted on all fit rows.
    rng = np.random.RandomState(0)
    hold = rng.rand(len(d)) < 0.05
    fit_i, hold_i = np.where(~hold)[0], np.where(hold)[0]

    def oof_te(idx):
        te = np.zeros((len(idx), 3))
        for a, b in KFold(5, shuffle=True, random_state=0).split(idx):
            tabs = te_tables(d.iloc[idx[a]])
            te[b] = np.c_[apply_te(d.key_d.values[idx[b]], d.key_s.values[idx[b]], tabs)]
        return te

    def with_te(idx, te):
        return X.iloc[idx].assign(te_d=te[:, 0], te_s=te[:, 1], n_s=te[:, 2])

    X_fit = with_te(fit_i, oof_te(fit_i))
    X_hold = with_te(hold_i, np.c_[apply_te(d.key_d.values[hold_i], d.key_s.values[hold_i], te_tables(d.iloc[fit_i]))])
    params = dict(n_estimators=3000, learning_rate=0.05, num_leaves=255, min_child_samples=50, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=12, verbose=-1, random_state=0)
    m = lgb.LGBMRegressor(**params).fit(X_fit, y[fit_i], eval_set=[(X_hold, y[hold_i])],
                                        callbacks=[lgb.early_stopping(100, verbose=False)])
    best = int(m.best_iteration_)
    print(f"early-stopping rows ({len(hold_i):,}): best_iter {best} of {params['n_estimators']}, {time.time()-t0:.0f}s", flush=True)
    # refit on all external rows with the chosen number of trees; encodings out-of-fold over all rows
    all_i = np.arange(len(d))
    m = lgb.LGBMRegressor(**dict(params, n_estimators=best)).fit(with_te(all_i, oof_te(all_i)), y)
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
    if os.path.exists(OUT):  # the table and the booster must come from the same fit: never keep an old table
        raise RuntimeError(f"{OUT} exists; move the current tables away first instead of mixing two fits")
    out.to_csv(OUT, index=False)
    # the fitted booster and its encodings, for scoring new listings (predictor.py). The text file is not on Git (size);
    # the accepted booster is tracked as ext_model.txt.gz (checksums: ext_model_artifacts.sha256)
    m.booster_.save_model(os.path.join(PROC, "ext_model.txt"))
    g, td, ts, ns = te_tables(d)
    pd.DataFrame({"key": list(td), "te_d": list(td.values())}).to_csv(os.path.join(PROC, "ext_model_te_district.csv"), index=False)
    pd.DataFrame({"key": list(ts), "te_s": list(ts.values()), "n_s": [ns[k] for k in ts]}).to_csv(os.path.join(PROC, "ext_model_te_street.csv"), index=False)
    with open(os.path.join(PROC, "ext_model_meta.json"), "w") as fh:
        json.dump(dict(global_mean=g, provinces=provs, front=FRONT, features=list(Xo.columns)), fh, ensure_ascii=False, indent=1)
    dev, _ = holdout(o)  # diagnostics on the development rows only (audit T05)
    zo = np.log(o.price_vnd.values[dev] / o.land_area_m2.values[dev])
    print(f"dev rows: corr(ext_model_z, our log ppm2) = {np.corrcoef(z[dev], zo)[0, 1]:.3f}; naive medAPE of ext_model_price "
          f"{np.median(np.abs(np.exp(out.ext_model_price_log.values[dev] - np.log(o.price_vnd.values[dev])) - 1))*100:.1f}% ; written {OUT}")


if __name__ == "__main__":
    main()
