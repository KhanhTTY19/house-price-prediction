#!/usr/bin/env python
"""Round 3 - the conclusions of run_post.py that may depend on the feature set, measured again with the FINAL
features of run_round2.py (qc/model_round2_final.json) and its tuned model, on the dev set (GroupKFold(5) by
split group). run_post.py measured them on the round-1 standard features.

--parts  weights     sample weights growing with |log price - median| (alpha 0 / 0.5 / 1), 3 seeds
         regions     a model trained on Ho Chi Minh City only against the global model on the same rows, 3 seeds
         importance  permutation importance by feature group (coordinates, external prices, description text,
                     poster type included), all outer folds, seed 0
Outputs: qc/model_recheck_weights.csv, qc/model_recheck_regions.csv, qc/model_recheck_importance.csv
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.model.data import QC, group_folds, holdout, load  # noqa: E402
from src.model.evaluate import metrics  # noqa: E402
from src.model.extra import Pack2, build_mats2, geo_for_cfg, load_aux, load_emb, load_ext  # noqa: E402
from src.model.features import base_table  # noqa: E402
from src.model.models import fit_predict  # noqa: E402
from src.model.run_post import feature_groups, predict_any  # noqa: E402
from src.model.text_model import prepare  # noqa: E402

LOGF = None
K = 5


def log(*s):
    msg = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in s)
    print(msg, flush=True)
    if LOGF:
        LOGF.write(msg + "\n")
        LOGF.flush()


def groups_final(cols):
    """run_post.feature_groups plus the groups added in stage 4 and round 2/3."""
    g = feature_groups([c for c in cols if not c.startswith(("txt_ridge", "txt_svd"))])
    coord = ("lat", "lon", "dist_centre_km", "rot45_a", "rot45_b", "geo_level")
    g.update({
        "Street-level price encoding (TE street)": [c for c in cols if c.startswith(("te_street", "te_street_d"))],
        "Description text (TF-IDF ridge + SVD)": [c for c in cols if c.startswith(("txt_ridge", "txt_svd"))],
        "External price priors": [c for c in cols if c.startswith("ext_")],
        "Coordinates (point, distance, rotation, level)": [c for c in cols if c.split("_old")[0] in coord],
        "Neighbour prices (k-NN, own and external listings)": [c for c in cols if c.startswith(("knn", "extknn"))],
        "Poster type": [c for c in cols if c in ("is_company_ad", "poster_is_business")],
        "Description embeddings": [c for c in cols if c.startswith("emb_")],
    })
    loc = g.get("Detailed location (TE district / ward)", [])
    g["Detailed location (TE district / ward)"] = [c for c in loc if not c.startswith(("te_street", "te_street_d"))]
    return {k: v for k, v in g.items() if v}


def fit_task(model, params, Xtr, ytr, Xva, ci, seed, threads, off, w, keep=False):
    p, m = fit_predict(model, params, Xtr, ytr, Xva, ci, seed=seed, threads=threads, sample_weight=w, return_model=True)
    return (np.asarray(p) + off, (m if keep else None))


def main():
    global LOGF
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="weights,regions,importance")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--threads-per-fit", type=int, default=5)
    a = ap.parse_args()
    parts = set(a.parts.split(","))
    LOGF = open(os.path.join(QC, "model_run_recheck.log"), "a")
    log("=" * 80)
    log("run_recheck start", vars(a))
    final = json.load(open(os.path.join(QC, "model_round2_final.json")))
    model = final["tuned_model"]
    params = final["params"].get(model) or json.load(open(os.path.join(QC, "model_compare_best_params.json")))[model]["global_best"]
    cfg = dict(final["feature_cfg"], native=False)
    log(f"final features {cfg} | {model} {params}")

    df = load()
    dev, _ = holdout(df)
    d = df.iloc[dev].reset_index(drop=True)
    y = np.log(d.price_vnd.values.astype(float))
    groups = d.split_group.values
    X, keys, native, txt = base_table(d)
    emb = {cfg["emb"]: load_emb(d, cfg["emb"])} if cfg.get("emb") else {}
    pack = Pack2(X, keys, native, y, groups, txt, prepare(d), ext=load_ext(d) if cfg.get("ext") else None,
                 geo=geo_for_cfg(d, cfg), emb=emb, aux=load_aux(d))
    folds = {s: group_folds(groups, K, s) for s in a.seeds}
    par = Parallel(n_jobs=a.n_jobs)
    thr = a.threads_per_fit
    hcm = d.province.values == "Hồ Chí Minh"

    def oof(seeds, mask=None, alpha=0.0):
        """OOF predictions; mask restricts training AND validation rows (region model)."""
        jobs, meta = [], []
        for s in seeds:
            for f in range(K):
                tr = np.where((folds[s] != f) & (mask if mask is not None else True))[0]
                va = np.where((folds[s] == f) & (mask if mask is not None else True))[0]
                meta.append((s, va, tr))
        mats = par(delayed(build_mats2)(pack, cfg, tr, va, s) for (s, va, tr) in meta)
        for (s, va, tr), (Xtr, Xva, ci, ytr, off, w, _) in zip(meta, mats):
            ww = (1 + alpha * np.abs(ytr - np.median(ytr))) if alpha > 0 else None
            jobs.append(delayed(fit_task)(model, params, Xtr, ytr, Xva, ci, s, thr, off, ww))
        out = {s: np.full(len(d), np.nan) for s in seeds}
        for (s, va, _), (p, _) in zip(meta, par(jobs)):
            out[s][va] = p
        return out

    base = None
    if parts & {"weights", "regions"}:
        log("[base] final features, no weights")
        base = oof(a.seeds)
    if "weights" in parts:
        rows = []
        dec = pd.qcut(y, 10, labels=False)
        for alpha in [0.0, 0.5, 1.0]:
            out = base if alpha == 0 else oof(a.seeds, alpha=alpha)
            for s in a.seeds:
                m = metrics(y, out[s])
                b1 = float(np.median(np.exp(out[s][dec == 0] - y[dec == 0]) - 1) * 100)
                b10 = float(np.median(np.exp(out[s][dec == 9] - y[dec == 9]) - 1) * 100)
                rows.append(dict(alpha=alpha, seed=s, medAPE=m["medAPE"], within20=m["within20"], bias_D1=b1, bias_D10=b10))
        r = pd.DataFrame(rows)
        r.to_csv(os.path.join(QC, "model_recheck_weights.csv"), index=False)
        log("  weights (mean over seeds):\n" + r.groupby("alpha")[["medAPE", "within20", "bias_D1", "bias_D10"]].mean().round(4).to_string())
    if "regions" in parts:
        out = oof(a.seeds, mask=hcm)
        rows = []
        for s in a.seeds:
            rows.append(dict(setting="global model on HCM rows", seed=s, **metrics(y[hcm], base[s][hcm])))
            rows.append(dict(setting="HCM-only model", seed=s, **metrics(y[hcm], out[s][hcm])))
        r = pd.DataFrame(rows)
        r.to_csv(os.path.join(QC, "model_recheck_regions.csv"), index=False)
        log("  HCM rows (mean over seeds):\n" + r.groupby("setting")[["medAPE", "within20"]].mean().round(4).to_string())
    if "importance" in parts:
        s0 = a.seeds[0]
        meta = [(np.where(folds[s0] != f)[0], np.where(folds[s0] == f)[0]) for f in range(K)]
        mats = par(delayed(build_mats2)(pack, cfg, tr, va, s0) for tr, va in meta)
        fits = par(delayed(fit_task)(model, params, Xtr, ytr, Xva, ci, s0, thr, off, None, True) for (Xtr, Xva, ci, ytr, off, w, _) in mats)
        rows = []
        rng = np.random.RandomState(0)
        for f, ((tr, va), (Xtr, Xva, ci, ytr, off, w, _), (_, mdl)) in enumerate(zip(meta, mats, fits)):
            base_rmse = np.sqrt(((predict_any(model, mdl, Xva, ci) + off - y[va]) ** 2).mean())
            for gname, gcols in groups_final(list(Xva.columns)).items():
                inc = []
                for _ in range(6):
                    Xp = Xva.copy()
                    Xp[gcols] = Xva[gcols].values[rng.permutation(len(Xp))]
                    inc.append(np.sqrt(((predict_any(model, mdl, Xp, ci) + off - y[va]) ** 2).mean()) - base_rmse)
                rows.append(dict(fold=f, group=gname, n_cols=len(gcols), rmse_increase=float(np.mean(inc)), base_rmse=base_rmse))
        r = pd.DataFrame(rows)
        r.to_csv(os.path.join(QC, "model_recheck_importance.csv"), index=False)
        log("  RMSE(log) increase when a group is shuffled:\n" + r.groupby("group").rmse_increase.agg(["mean", "std"]).sort_values("mean", ascending=False).round(4).to_string())
    log("run_recheck done")


if __name__ == "__main__":
    main()
