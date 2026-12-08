#!/usr/bin/env python
"""Leakage check of the dev / test split that does not use the price.

A test listing has a "twin" when dev holds a listing with the same province, district, street, number of floors and
bedrooms and a land area within 5% (a likely re-post of the same house that the split groups did not merge). The
error of test rows with a twin is compared with the other test rows; the same is done inside the dev
cross-validation (twin in another fold; S2 final CV, chosen parameters, seed 0). If near-copies still helped the score,
rows with a twin would be predicted much better than the others. No model is fitted.
Inputs: qc/s2/tune_screen/oof/T0_it3000.csv.gz (dev) and, after the final test, qc/s2/final_test/test_predictions.csv.
Output: qc/s2/leak_twins.csv
    python src/model_check/leak_twins.py
"""
import argparse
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
    ap.add_argument("--dev-oof", default=os.path.join(QC, "s2", "tune_screen", "oof", "T0_it3000.csv.gz"))
    ap.add_argument("--test-pred", default=os.path.join(QC, "s2", "final_test", "test_predictions.csv"))
    a = ap.parse_args()
    df = load()
    dev, _ = holdout(df)
    rows = []
    p = a.test_pred
    if os.path.exists(p):
        t = pd.read_csv(p)
        dte = df.set_index("listing_uid").loc[t.listing_uid].reset_index()
        tw = twins(dte, df.iloc[dev])
        e = ape(t.y_log.values, t.pred_log.values)
        for nm, m in [("test rows with a dev twin", tw), ("other test rows", ~tw), ("all test rows", np.ones(len(t), bool))]:
            rows.append(dict(where="test (final model)", group=nm, n=int(m.sum()), share=float(m.mean()), medAPE=float(np.median(e[m]))))
    if os.path.exists(a.dev_oof):
        d = df.iloc[dev].reset_index(drop=True)
        o = pd.read_csv(a.dev_oof)
        o = o[o.seed == 0].set_index("listing_uid").reindex(d.listing_uid.values)
        fid = group_folds(d.split_group.values, K, 0)
        if o.pred_log.isna().any() or not (o.fold.values == fid).all():
            raise ValueError(f"{a.dev_oof}: seed-0 OOF does not cover the dev rows on the grouped folds of seed 0")
        tw = np.zeros(len(d), bool)
        for f in range(K):
            va = np.where(fid == f)[0]
            tw[va] = twins(d.iloc[va], d.iloc[np.where(fid != f)[0]])
        e = ape(np.log(d.price_vnd.values.astype(float)), o.pred_log.values)
        for nm, m in [("dev rows with a twin in another fold", tw), ("other dev rows", ~tw)]:
            rows.append(dict(where="dev cross-validation (S2, seed 0)", group=nm, n=int(m.sum()), share=float(m.mean()), medAPE=float(np.median(e[m]))))
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(QC, "s2", "leak_twins.csv"), index=False)
    print(r.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
