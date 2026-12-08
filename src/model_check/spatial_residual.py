#!/usr/bin/env python
"""Spatial residual check on the S2 step-A out-of-fold predictions (no coordinates, no external data); no model fitted.

Residual r = log price - step-A OOF prediction (run steps_compare, seed 0). For each dev row: mean residual of its 10
nearest listings in the other folds (seed-0 grouped folds), by coordinate source: built from the address ("old", the
S2 coordinates) and the source's own coordinates ("new"). Controls: 10 random listings of the same ward / street in the
other folds. gain_pts = medAPE drop when the prediction is corrected by beta x neighbour residual, beta fitted on the
other folds (a diagnostic of remaining spatial signal, not a model).
    python src/model_check/spatial_residual.py [OOF_A.csv.gz OUT_DIR]
(defaults: data/processed/qc/s2/steps_compare/oof/A.csv.gz, data/processed/qc/s2/spatial_residual_A_new; the output
directory must not exist)
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.model.data import QC, group_folds, holdout, load  # noqa: E402
from src.model.evaluate import province_group  # noqa: E402
from src.model.extra import load_geo_sources  # noqa: E402
from src.model_check.coords_audit import tier_of  # noqa: E402

K = 5


def ape(y, p):
    return np.abs(np.exp(np.asarray(p) - np.asarray(y)) - 1)


def main(oof_path, out_dir):
    os.makedirs(out_dir, exist_ok=False)
    df = load()
    dev, _ = holdout(df)
    d = df.iloc[dev].reset_index(drop=True)
    y = np.log(d.price_vnd.values.astype(float))
    o = pd.read_csv(oof_path)
    o = o[o.seed == 0].set_index("listing_uid")
    if len(o) != len(d) or set(o.index) != set(d.listing_uid):
        raise ValueError("step-A OOF (seed 0) does not cover the dev set exactly")
    pred = o.pred_log.reindex(d.listing_uid).values
    fid = group_folds(d.split_group.values, K, 0)
    if not (o.fold.reindex(d.listing_uid).values == fid).all():
        raise ValueError("OOF folds differ from group_folds(split_group, 5, 0)")
    r = y - pred
    rng = np.random.default_rng(1)
    nb = {}
    names = {"old": "built from address (S2)", "new": "source's own"}
    for src, g in load_geo_sources(d, ["old", "new"]).items():
        v = np.full(len(d), np.nan)
        for f in range(K):
            tr = np.where((fid != f) & g.lat.notna().values)[0]
            va = np.where((fid == f) & g.lat.notna().values)[0]
            tree = BallTree(np.radians(g[["lat", "lon"]].values[tr]), metric="haversine")
            _, ind = tree.query(np.radians(g[["lat", "lon"]].values[va]), k=10)
            v[va] = r[tr][ind].mean(1)
        nb[f"10 nearest, {names[src]} coordinates"] = v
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
        nb[f"control: 10 random, same {nm}"] = v
    dims = {"all": np.array(["all"] * len(d)), "region": province_group(d.province.values), "own coordinate tier": tier_of(d)}
    rows = []
    for nm, v in nb.items():
        ok = np.isfinite(v)
        beta = np.full(len(d), np.nan)
        for f in range(K):
            m = ok & (fid != f)
            beta[fid == f] = (r[m] * v[m]).sum() / (v[m] ** 2).sum()
        adj = np.where(ok, pred + beta * np.nan_to_num(v), pred)
        for dim, lab in dims.items():
            for grp in pd.unique(lab):
                m = (lab == grp) & ok
                if m.sum() < 50:
                    continue
                rows.append(dict(neighbours=nm, dimension=dim, group=grp, n=int(m.sum()),
                                 corr_residual=float(np.corrcoef(r[m], v[m])[0, 1]), beta=float(np.median(beta[m])),
                                 medAPE_stepA=float(np.median(ape(y[m], pred[m]))),
                                 gain_pts=float((np.median(ape(y[m], pred[m])) - np.median(ape(y[m], adj[m]))) * 100)))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(out_dir, "spatial_residual_A.csv"), index=False)
    pd.set_option("display.width", 220)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    args = sys.argv[1:] or [os.path.join(QC, "s2", "steps_compare", "oof", "A.csv.gz"), os.path.join(QC, "s2", "spatial_residual_A_new")]
    main(*args)
