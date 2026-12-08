#!/usr/bin/env python
"""Overlap between our listings and the external (tinixai) listings, and the test error on the subgroups.

The external prices enter the model only as features (street / district tables and the transfer model). If one of
our houses had already been listed on the external site, its own earlier asking price would sit inside those
features. This script measures how often that can happen and reports the test error with and without such rows.

Match rule (the price is used only here, never as a feature): same normalised street key, the same asking price and a
land area within 2%. Matching also happens by chance (round prices on long streets), so the same rule is applied to
placebo copies of our listings with the area or the price moved by 10%; the gap between the real and the placebo
rate is the share that is likely to be the same house. A matched listing is therefore NOT proven to be the same house.

Outputs (qc/):
  ext_overlap_summary.csv           match rate, placebo rates, matched rows by source and month
  ext_overlap_rows.csv              one row per listing: matched yes/no
  s2/final_test/test_subgroups.csv  after the final test: test error overall, without matched rows, without rows
                                    that have a dev twin (src/model_check/leak_twins.py), and without both
    python src/model_check/ext_overlap.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.model.data import QC, holdout, load  # noqa: E402
from src.model.evaluate import metrics  # noqa: E402
from src.model.tables.external_prices import load_external, spatial_key, street_key  # noqa: E402
from src.model_check.leak_twins import twins  # noqa: E402

AREA_TOL = 0.02


def match(o, e, price_mult=1.0, area_mult=1.0, round_price=False):
    q = o[o.key_s.notna()].copy()
    q["price"] = q.price * price_mult
    if round_price:
        q["price"] = q.price.round(-6)
    q["area"] = q.area * area_mult
    m = q.merge(e, on=["key_s", "price"], suffixes=("", "_e"))
    m = m[(m.area_e / m.area - 1).abs() <= AREA_TOL]
    return o.uid.isin(m.uid).values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-pred", default=os.path.join(QC, "s2", "final_test", "test_predictions.csv"))
    a = ap.parse_args()
    ext = load_external()
    df = load()
    dev, test = holdout(df)
    o = pd.DataFrame({"uid": df.listing_uid.values, "source": df.source.values,
                      "month": pd.to_datetime(df.posted_date).dt.to_period("M").astype(str).values})
    o["key_d"] = [spatial_key(p, q) for p, q in zip(df.province, df.district_old)]
    o["key_s"] = np.where(df.street.notna(), o.key_d.fillna("") + "|" + df.street.map(street_key), None)
    o["price"] = df.price_vnd.values.astype(float)
    o["area"] = df.land_area_m2.values.astype(float)
    e = ext[ext.key_s.notna()][["key_s", "price", "area"]]

    hit = match(o, e)
    rows = [dict(item="matched (same street, same price, area within 2%)", value=100 * hit.mean(), n=int(hit.sum()))]
    for pm, am, lab in [(1.0, 1.10, "placebo: area +10%"), (1.0, 0.90, "placebo: area -10%"),
                        (1.10, 1.0, "placebo: price +10% (rounded to 1 million)"), (0.90, 1.0, "placebo: price -10% (rounded to 1 million)")]:
        h = match(o, e, pm, am, round_price=(pm != 1.0))
        rows.append(dict(item=lab, value=100 * h.mean(), n=int(h.sum())))
    is_test = np.zeros(len(df), bool)
    is_test[test] = True
    rows.append(dict(item="matched, test rows (% of test)", value=100 * hit[is_test].mean(), n=int(hit[is_test].sum())))
    for k, v in pd.Series(o.source[hit]).value_counts().items():
        rows.append(dict(item=f"matched by source: {k}", value=np.nan, n=int(v)))
    for k, v in pd.Series(o.month[hit]).value_counts().sort_index().items():
        rows.append(dict(item=f"matched by our posting month: {k}", value=np.nan, n=int(v)))
    em = pd.to_datetime(ext.posted_date)
    rows.append(dict(item=f"external posting dates: {em.min():%Y-%m-%d} to {em.max():%Y-%m-%d}", value=np.nan, n=len(ext)))
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(QC, "ext_overlap_summary.csv"), index=False)
    pd.DataFrame({"listing_uid": o.uid, "ext_match": hit}).to_csv(os.path.join(QC, "ext_overlap_rows.csv"), index=False)
    print(summ.round(2).to_string(index=False))

    p = a.test_pred
    if not os.path.exists(p):
        return
    t = pd.read_csv(p)
    dte = df.set_index("listing_uid").loc[t.listing_uid].reset_index()
    tw = twins(dte, df.iloc[dev])
    mt = pd.Series(hit, index=o.uid).reindex(t.listing_uid).values.astype(bool)
    res = []
    for nm, m in [("all test rows", np.ones(len(t), bool)), ("not matched with an external listing", ~mt),
                  ("matched with an external listing", mt), ("no similar listing (twin) in dev", ~tw),
                  ("with a twin in dev", tw), ("neither matched nor with a twin", ~mt & ~tw)]:
        res.append(dict(subgroup=nm, n=int(m.sum()), share=float(m.mean()), **metrics(t.y_log.values[m], t.pred_log.values[m])))
    res = pd.DataFrame(res)
    res.to_csv(os.path.join(os.path.dirname(p), "test_subgroups.csv"), index=False)
    print(res[["subgroup", "n", "share", "medAPE", "within20", "R2"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
