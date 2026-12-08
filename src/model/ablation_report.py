"""Paired summary of ONE ablation run directory (15 folds = 5 folds x 3 seeds), after checking that the run is
complete and comes from a single snapshot. Descriptive only: the folds share training rows, so p-values are not tests
of independent observations. --configs limits the check and the summary to some configurations of the run (a stored
run may ship the out-of-fold files of these configurations only, see data/processed/qc/s2/README.md).
    python src/model/ablation_report.py --run data/processed/qc/s2/<run> [--reference A] [--configs A,B] [--out FILE]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.model.run_ablation import K, code_hash, md5  # noqa: E402
from src.model.data import PROC, QC  # noqa: E402


def check_run(run, names=None):
    """The run's outputs are unchanged, from one run id, on the current data / split; for each configuration of
    `names` (default: all of the run) all seeds and folds are present and its out-of-fold file is complete."""
    m = json.load(open(os.path.join(run, "manifest.json")))
    if m.get("status") != "complete":
        raise ValueError(f"run status is {m.get('status')!r}, not complete")
    for f, h in m["outputs_md5"].items():
        if md5(os.path.join(run, f)) != h:
            raise ValueError(f"{f} changed after the run")
    if m["inputs"]["code_sha256"] != code_hash():
        print("note: the current code differs from the code of this run (hash in manifest.json)")
    for name, key in [("housing_merged.csv", "housing_merged_md5")]:
        if md5(os.path.join(PROC, name)) != m["inputs"][key]:
            raise ValueError(f"{name} differs from the run's input")
    if md5(os.path.join(QC, "model_split.csv")) != m["inputs"]["split_md5"]:
        raise ValueError("model_split.csv differs from the run's input")
    r, f = pd.read_csv(os.path.join(run, "results.csv")), pd.read_csv(os.path.join(run, "folds.csv"))
    fmap = pd.read_csv(os.path.join(run, "fold_map.csv"))
    seeds = m["inputs"]["seeds"]
    names = list(m["configs"]) if names is None else list(names)
    if any(nm not in m["configs"] for nm in names):
        raise ValueError(f"configurations {names} not all in the run {list(m['configs'])}")
    if set(r.run_id) != {m["run_id"]} or set(f.run_id) != {m["run_id"]}:
        raise ValueError("results from more than one run")
    for nm in names:
        rr, ff = r[r.setting == nm], f[f.setting == nm]
        if sorted(rr.seed) != sorted(seeds):
            raise ValueError(f"{nm}: seeds {sorted(rr.seed)} != {sorted(seeds)}")
        if len(ff) != len(seeds) * K or ff.duplicated(["seed", "fold"]).any():
            raise ValueError(f"{nm}: {len(ff)} fold rows, expected {len(seeds) * K}")
        o = pd.read_csv(os.path.join(run, m["configs"][nm]["oof"]))
        if md5(os.path.join(run, m["configs"][nm]["oof"])) != m["configs"][nm]["oof_md5"]:
            raise ValueError(f"{nm}: oof file changed")
        for s in seeds:
            os_ = o[o.seed == s]
            if len(os_) != len(fmap) or set(os_.listing_uid) != set(fmap.listing_uid) or not np.isfinite(os_.pred_log).all():
                raise ValueError(f"{nm} seed {s}: out-of-fold predictions incomplete")
            if not (os_.set_index("listing_uid").fold.reindex(fmap.listing_uid).values == fmap[f"fold_s{s}"].values).all():
                raise ValueError(f"{nm} seed {s}: folds differ from fold_map.csv")
    return m, r, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--reference", default="A")
    ap.add_argument("--configs", default=None)
    ap.add_argument("--out", default=None, help="CSV file for the summary (default: print only; the run is not modified)")
    a = ap.parse_args()
    names = a.configs.split(",") if a.configs else None
    m, r, f = check_run(a.run, names)
    ref = f[f.setting == a.reference].set_index(["seed", "fold"]).medAPE
    rows = []
    for nm in names or m["configs"]:
        v = f[f.setting == nm].set_index(["seed", "fold"]).medAPE.reindex(ref.index)
        diff = (v - ref) * 100  # positive = worse than the reference
        rr = r[r.setting == nm]
        rows.append(dict(setting=nm, n_features=m["configs"][nm]["n_features"], medAPE_seedmean=rr.medAPE.mean() * 100,
                         sd_seeds=rr.medAPE.std() * 100, diff_vs_ref_pts=diff.mean(), diff_sd_pts=diff.std(),
                         folds_worse=int((diff > 0).sum()), folds_better=int((diff < 0).sum()),
                         t_p_descriptive=stats.ttest_rel(v, ref).pvalue if nm != a.reference else np.nan,
                         nonfinite_rows=int((rr.get("nonfinite_metrics", pd.Series(dtype=str)).fillna("") != "").sum())))
    out = pd.DataFrame(rows)
    if a.out:
        out.to_csv(a.out, index=False)
    pd.set_option("display.width", 200)
    print(f"run {m['run_id']}  code {m['inputs']['code_sha256'][:12]}  split {m['inputs']['split_md5'][:12]}")
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
