#!/usr/bin/env python
"""Reference point for the error: how far apart are the asking prices of listings of the same house?

For every house group with at least two listings, each listing is "predicted" by the median asking price of the
other listings of its group (leave-one-out), and the usual percentage error is computed. This is a reference, not a
lower bound of the model error: a group may join two different houses (the error is then too high), and identical
re-posts with the same price give an error of exactly zero (too low). Both cases are reported (all pairs, and only
the listings whose price differs from the leave-one-out median). Done for the two group definitions:
house_group_id (notebook 03) and split_group (src/clean/house_groups.py, used for every split).

Output: qc/noise_floor.csv
    python src/model_check/noise_floor.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.model.data import QC, load  # noqa: E402


def reference(df, col):
    sz = df.groupby(col).price_vnd.transform("size")
    multi = df[sz > 1].copy()

    def loo(s):
        v = s.values
        return pd.Series([np.median(np.delete(v, i)) for i in range(len(v))], index=s.index)

    multi["loo"] = multi.groupby(col).price_vnd.transform(loo)
    ape = (multi.loo / multi.price_vnd - 1).abs()
    same = ape < 1e-9
    return [dict(groups=col, subset="all listings of groups with 2+ listings", n_groups=multi[col].nunique(), n_rows=len(multi),
                 share_identical=float(same.mean()), medAPE=float(ape.median()), within20=float((ape <= .2).mean())),
            dict(groups=col, subset="price differs from the leave-one-out median", n_groups=multi[~same][col].nunique(),
                 n_rows=int((~same).sum()), share_identical=0.0, medAPE=float(ape[~same].median()),
                 within20=float((ape[~same] <= .2).mean()))]


def main():
    df = load()
    rows = reference(df, "house_group_id") + reference(df, "split_group")
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(QC, "noise_floor.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
