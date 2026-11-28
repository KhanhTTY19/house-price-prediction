"""Does time matter for PREDICTION?  Time-forward test on tinixai (same source, 2025-06 .. 2026-03).

Train on 2025-06..2025-12, test on 2026-01..2026-03 (strictly later).  Hà Nội + Hồ Chí Minh only.
    S0  static model, no time information
    S1  static model on detrended target; trend = linear fit of the hedonic month index estimated on TRAIN months
        only and extrapolated to the test months (this is what could be done in practice)
    S2  same as S1 but with the TRUE hedonic index of the test months (oracle, upper bound, not usable)
Also a diagnostic: S0 trained on tinixai predicting OUR crawl (2026-10/11): mixes source gap and time gap.
Outputs data/processed/qc/time_forward_test.csv (+ json). Run: python src/external/time_forward_test.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "external"))
from time_index import hedonic  # noqa: E402

OUT = os.path.join(ROOT, "data", "processed"); QC = os.path.join(OUT, "qc")
RNG = np.random.RandomState(0)
CITIES = ["Hà Nội", "Hồ Chí Minh"]
NUM = ["log_area", "floors", "bedrooms", "bathrooms", "frontage_m", "road_width_m"]


def feats(d, cats):
    X = pd.DataFrame({"log_area": np.log(d.area_m2.values)}, index=d.index)
    for c in NUM[1:]:
        X[c] = pd.to_numeric(d[c], errors="coerce")
    X["frontage_type"] = d.frontage_type.fillna("unk").map({"hẻm/ngõ": 0, "mặt phố": 1, "unk": 2})
    X["villa"] = (d.property_group == "Biệt thự/Shophouse").astype(int)
    X["district"] = d.district_key.map(cats).fillna(-1)
    return X


def fit_predict(tr, te, offset_tr=None, offset_te=None):
    cats = {k: i for i, k in enumerate(sorted(tr.district_key.dropna().unique()))}
    Xtr, Xte = feats(tr, cats), feats(te, cats)
    y = np.log(tr.ppm2_vnd.values) - (0 if offset_tr is None else offset_tr)
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, max_leaf_nodes=63, random_state=0,
                                      categorical_features=[Xtr.columns.get_loc("district")] if len(cats) < 250 else None)
    m.fit(Xtr, y)
    p = m.predict(Xte) + (0 if offset_te is None else offset_te)
    return np.exp(p)


def metrics(y_true, y_pred):
    ape = np.abs(y_pred - y_true) / y_true
    return dict(median_ape=float(np.median(ape)), within20=float((ape <= 0.2).mean()),
                bias_median_log=float(np.median(np.log(y_pred / y_true))))


if __name__ == "__main__":
    a = pd.read_parquet(os.path.join(OUT, "external_listings.parquet"))
    a["posted_date"] = pd.to_datetime(a.posted_date)
    a["period"] = a.posted_date.dt.to_period("M").astype(str)
    t = a[(a.window == "tinixai_2025_26") & a.province_new.isin(CITIES) & a.district_key.notna()].copy()
    print("tinixai HN+HCM listings (re-posts already removed in build_external):", len(t))
    train_m = ["2025-06", "2025-07", "2025-08", "2025-09", "2025-10", "2025-11", "2025-12"]
    test_m = ["2026-01", "2026-02", "2026-03"]
    rows = []
    out_pred = []
    for city in CITIES:
        c = t[t.province_new == city]
        tr = c[c.period.isin(train_m)]; te = c[c.period.isin(test_m)]
        tr = tr.sample(min(len(tr), 300_000), random_state=0); te = te.sample(min(len(te), 100_000), random_state=0)
        # hedonic index on train months only -> linear trend -> extrapolate
        idx_tr, _ = hedonic(tr.assign(period=tr.period), ref="2025-06")
        mnum = lambda p: (pd.Period(p) - pd.Period("2025-06")).n
        x = np.array([mnum(p) for p in idx_tr.period]); yv = idx_tr.coef.values
        slope, icpt = np.polyfit(x, yv, 1)
        trend = lambda per: icpt + slope * np.array([mnum(p) for p in per])
        # oracle index of test months (fit on train+test, ref same)
        idx_all, _ = hedonic(pd.concat([tr, te]), ref="2025-06"); true_map = dict(zip(idx_all.period, idx_all.coef))
        p0 = fit_predict(tr, te)
        p1 = fit_predict(tr, te, offset_tr=trend(tr.period), offset_te=trend(te.period))
        p2 = fit_predict(tr, te, offset_tr=tr.period.map(true_map).values.astype(float), offset_te=te.period.map(true_map).values.astype(float))
        for name, p in [("S0 không dùng thời gian", p0), ("S1 xu hướng ngoại suy từ train", p1), ("S2 chỉ số thật (oracle)", p2)]:
            r = metrics(te.ppm2_vnd.values, p); r.update(city=city, model=name, month="all test", n_test=len(te)); rows.append(r)
            for m_ in test_m:
                k = (te.period == m_).values
                r = metrics(te.ppm2_vnd.values[k], p[k]); r.update(city=city, model=name, month=m_, n_test=int(k.sum())); rows.append(r)
        rows.append(dict(city=city, model="train trend (log/month)", month=f"slope={slope:.4f}", n_test=len(tr)))
        # diagnostic: apply S0 trained on ALL tinixai months of this city to our crawl
        ours = a[(a.window == "ours_2026_11") & (a.province_new == city) & (a.posted_date >= "2026-10-01") & a.district_key.notna()]
        full = c.sample(min(len(c), 300_000), random_state=1)
        pr = fit_predict(full, ours)
        r = metrics(ours.ppm2_vnd.values, pr); r.update(city=city, model="S0 tinixai -> our crawl 2026-11 (nguồn+thời gian)", month="2026-10/11", n_test=len(ours)); rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(QC, "time_forward_test.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(res.round(4).to_string())
