#!/usr/bin/env python
"""Leakage check of the dev / test split that does not use the price.

A test listing has a "twin" when dev holds a listing with the same province, district, street, number of floors and
bedrooms and a land area within 5% (a likely re-post of the same house that the split groups did not merge). The
error of test rows with a twin is compared with the other test rows; the same is done inside the dev
cross-validation (twin in another fold, final round-3 ensemble). If near-copies still helped the score, rows with a
twin would be predicted much better than the others.
Run after run_round2.py and run_holdout.py --tag _r3.
Output: qc/leak_twins.csv
    python src/model_check/leak_twins.py [--tag _r3]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.model.data import QC, group_folds, holdout, load  # noqa: E402

K = 5


def ape(y, p):
    return np.abs(np.exp(np.asarray(p) - np.asarray(y)) - 1)


def twins(a, b):
    """For each row of a: does b hold a listing with the same province, district, street, floors, bedrooms and a
    land area within 5%? (the price is not used)."""
    def key(x):
        return (x.province.astype(str) + "|" + x.district_old.astype(str) + "|" + x.street.astype(str) + "|" +
                x.num_floors.astype(str) + "|" + x.num_bedrooms.astype(str)).values
    ka, kb = key(a), key(b)
    bb = pd.DataFrame({"k": kb, "area": b.land_area_m2.values}).dropna().groupby("k").area.apply(np.sort)
    out = np.zeros(len(a), bool)
    for i in np.where(a.street.notna().values & pd.Series(ka).isin(bb.index).values)[0]:
        ar = bb[ka[i]]
        j = np.searchsorted(ar, a.land_area_m2.values[i])
        near = ar[max(j - 1, 0):j + 1]
        out[i] = len(near) > 0 and np.min(np.abs(near / a.land_area_m2.values[i] - 1)) <= 0.05
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_r3")
    a = ap.parse_args()
    df = load()
    dev, _ = holdout(df)
    rows = []
    p = os.path.join(QC, f"model_holdout_predictions{a.tag}.csv")
    if os.path.exists(p):
        t = pd.read_csv(p)
        dte = df.set_index("listing_uid").loc[t.listing_uid].reset_index()
        tw = twins(dte, df.iloc[dev])
        e = ape(t.y_log.values, t.pred_log.values)
        for nm, m in [("test rows with a dev twin", tw), ("other test rows", ~tw), ("all test rows", np.ones(len(t), bool))]:
            rows.append(dict(where="test (final model)", group=nm, n=int(m.sum()), share=float(m.mean()), medAPE=float(np.median(e[m]))))
    p = os.path.join(QC, "model_oof_round2.parquet")
    if os.path.exists(p):
        d = df.iloc[dev].reset_index(drop=True)
        oof = pd.read_parquet(p)
        assert (oof.listing_uid.values == d.listing_uid.values).all()
        fid = group_folds(d.split_group.values, K, 0)
        tw = np.zeros(len(d), bool)
        for f in range(K):
            va = np.where(fid == f)[0]
            tw[va] = twins(d.iloc[va], d.iloc[np.where(fid != f)[0]])
        k = len(json.load(open(os.path.join(QC, "model_round2_final.json")))["models"])
        e = ape(oof.y_log.values, oof[f"r2__ens_top{k}_s0"].values)  # final ensemble, seed 0 (folds of seed 0)
        for nm, m in [("dev rows with a twin in another fold", tw), ("other dev rows", ~tw)]:
            rows.append(dict(where="dev cross-validation (final ensemble)", group=nm, n=int(m.sum()), share=float(m.mean()), medAPE=float(np.median(e[m]))))
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(QC, "leak_twins.csv"), index=False)
    print(r.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
