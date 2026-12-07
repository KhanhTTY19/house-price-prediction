#!/usr/bin/env python
"""Do coordinates hold price information that the model without coordinates has not used? (motivation for adding
the coordinate feature group in round 3; no model is fitted here.)

Residuals r = log price - out-of-fold prediction of the stage-4 model (no coordinates, CatBoost + TE, seed 0). For
each dev row: the mean residual of its 10 nearest listings in the other folds, per coordinate source. If neighbours'
residuals predict a row's residual, location still holds unexplained price information. Controls: 10 random listings
of the same ward / same street in the other folds (the model already encodes ward and street prices).
gain_pts = medAPE drop when the prediction is corrected by beta x neighbour residual (beta fitted on the other folds).
Run after run_improve.py and coords_audit.py.
Output: qc/geo_signal_residual.csv
    python src/model_check/coords_signal.py
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.model.data import QC, group_folds, holdout, load  # noqa: E402
from src.model.evaluate import province_group  # noqa: E402
from src.model.extra import GEO_SOURCES, load_geo_sources  # noqa: E402
from src.model_check.coords_audit import tier_of  # noqa: E402

K = 5


def ape(y, p):
    return np.abs(np.exp(np.asarray(p) - np.asarray(y)) - 1)


def main():
    df = load()
    dev, _ = holdout(df)
    d = df.iloc[dev].reset_index(drop=True)
    y = np.log(d.price_vnd.values.astype(float))
    oof = pd.read_parquet(os.path.join(QC, "model_oof_improve.parquet"))
    assert (oof.listing_uid.values == d.listing_uid.values).all()
    pred = oof["imp__final_cat_te_s0"].values
    r = y - pred
    fid = group_folds(d.split_group.values, K, 0)
    rng = np.random.default_rng(1)
    nb = {}
    geo = load_geo_sources(d, [s for s in GEO_SOURCES if s != "both"])
    for src, g in geo.items():
        v = np.full(len(d), np.nan)
        for f in range(K):
            tr = np.where((fid != f) & g.lat.notna().values)[0]
            va = np.where((fid == f) & g.lat.notna().values)[0]
            tree = BallTree(np.radians(g[["lat", "lon"]].values[tr]), metric="haversine")
            _, ind = tree.query(np.radians(g[["lat", "lon"]].values[va]), k=10)
            v[va] = r[tr][ind].mean(1)
        nb[f"10 nearest by {src}"] = v
    for nm, key in [("ward", d.province.astype(str) + "|" + d.district_old.astype(str) + "|" + d.ward.fillna("?").astype(str)),
                    ("street", d.province.astype(str) + "|" + d.district_old.astype(str) + "|" + d.street.astype(str))]:
        key = key.values
        v = np.full(len(d), np.nan)
        for f in range(K):
            tr = np.where(fid != f)[0]
            pool = pd.Series(tr).groupby(key[tr]).apply(np.array)
            for i in np.where(fid == f)[0]:
                if nm == "street" and pd.isna(d.street.values[i]):
                    continue
                cand = pool.get(key[i])
                if cand is not None and len(cand) >= 3:
                    v[i] = r[rng.choice(cand, min(10, len(cand)), replace=False)].mean()
        nb[f"control: 10 random of same {nm}"] = v
    dims = {"all": np.array(["all"] * len(d)), "region": province_group(d.province.values), "own coordinate tier": tier_of(d)}
    rows = []
    for nm, v in nb.items():
        ok = np.isfinite(v)
        beta = np.full(len(d), np.nan)
        for f in range(K):
            o = ok & (fid != f)
            beta[fid == f] = (r[o] * v[o]).sum() / (v[o] ** 2).sum()
        adj = np.where(ok, pred + beta * np.nan_to_num(v), pred)
        for dim, lab in dims.items():
            for grp in pd.unique(lab):
                m = (lab == grp) & ok
                if m.sum() < 50:
                    continue
                rows.append(dict(neighbours=nm, dimension=dim, group=grp, n=int(m.sum()),
                                 corr_residual=float(np.corrcoef(r[m], v[m])[0, 1]), beta=float(np.median(beta[m])),
                                 medAPE_model=float(np.median(ape(y[m], pred[m]))),
                                 gain_pts=float((np.median(ape(y[m], pred[m])) - np.median(ape(y[m], adj[m]))) * 100)))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(QC, "geo_signal_residual.csv"), index=False)
    pd.set_option("display.width", 220)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
