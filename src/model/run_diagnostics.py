#!/usr/bin/env python
"""Diagnostics the course asks for (L7 / L12), all on the dev set with the final round-2 features:

train_val   training error next to validation error for the final XGBoost, Ridge and an unpruned decision tree
            (over- / under-fitting check)
learning    learning curve: validation and training error against the share of training houses used
hyper       effect of two hyper-parameters of the final XGBoost: number of trees (one fit, prefix predictions)
            and maximum depth
paired      paired comparison of the final models from their saved out-of-fold predictions: per-fold medAPE,
            paired t-test and Wilcoxon test against the best single model and the ensemble
Outputs: qc/model_diag_train_val.csv, qc/model_diag_learning_curve.csv, qc/model_diag_hyper.csv, qc/model_diag_paired.csv
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.model.data import QC, group_folds, holdout, load  # noqa: E402
from src.model.evaluate import metrics  # noqa: E402
from src.model.extra import Pack2, build_mats2, load_ext, load_geo  # noqa: E402
from src.model.features import base_table  # noqa: E402
from src.model.models import _as_category, fit_predict  # noqa: E402
from src.model.text_model import prepare  # noqa: E402

LOGF = None


def log(*s):
    msg = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in s)
    print(msg, flush=True)
    if LOGF:
        LOGF.write(msg + "\n")
        LOGF.flush()


def fit_both(model, params, Xtr, ytr, Xva, ci, seed, threads, off_tr, off_va):
    """Predictions on the train rows and on the validation rows."""
    p_va, m = fit_predict(model, params, Xtr, ytr, Xva, ci, seed=seed, threads=threads, return_model=True)
    if model.startswith("xgb"):
        Xtr_c, _ = _as_category(Xtr, Xva, ci)
        p_tr = m.predict(Xtr_c)
    elif model.startswith("lgbm"):
        from src.model.models import _nan_negative
        p_tr = m.predict(_nan_negative(Xtr, ci))
    elif model.startswith("cat"):
        from src.model.models import _cat_strings
        p_tr = m.predict(_cat_strings(Xtr, ci))
    else:
        p_tr = m.predict(Xtr)
    return np.asarray(p_tr) + off_tr, np.asarray(p_va) + off_va


def fit_prefix(params, Xtr, ytr, Xva, ci, seed, threads, off_va, steps):
    """One XGBoost fit; validation predictions using only the first k trees for each k in steps."""
    _, m = fit_predict("xgb", params, Xtr, ytr, Xva, ci, seed=seed, threads=threads, return_model=True)
    _, Xva_c = _as_category(Xtr, Xva, ci)
    return {k: np.asarray(m.predict(Xva_c, iteration_range=(0, k))) + off_va for k in steps}


def main():
    global LOGF
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="train_val,learning,hyper,paired")
    ap.add_argument("--n-jobs", type=int, default=5)
    ap.add_argument("--threads-per-fit", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    parts = set(a.parts.split(","))
    LOGF = open(os.path.join(QC, "model_run_diagnostics.log"), "a")
    log("=" * 80)
    log("run_diagnostics start", vars(a))

    final = json.load(open(os.path.join(QC, "model_round2_final.json")))
    cfg = dict(final["feature_cfg"])
    cfg["native"] = False
    xgb_params = final["params"]["xgb"]
    bp = json.load(open(os.path.join(QC, "model_compare_best_params.json")))

    df = load()
    dev, _ = holdout(df)
    d = df.iloc[dev].reset_index(drop=True)
    y = np.log(d.price_vnd.values.astype(float))
    groups = d.house_group_id.values
    n, K = len(d), 5
    X, keys, native, txt = base_table(d)
    pack = Pack2(X, keys, native, y, groups, txt, prepare(d), ext=load_ext(d), geo=load_geo(d), emb={}, posted=d.posted_date.values)
    fid = group_folds(groups, K, a.seed)
    o_tr = {f: np.where(fid != f)[0] for f in range(K)}
    o_va = {f: np.where(fid == f)[0] for f in range(K)}
    par = Parallel(n_jobs=a.n_jobs)
    thr = a.threads_per_fit
    log("building the 5 fold matrices (final round-2 features)")
    mats = par(delayed(build_mats2)(pack, cfg, o_tr[f], o_va[f], a.seed) for f in range(K))

    def mfmt(m):
        return f"medAPE {m['medAPE']*100:.2f}% MAE {m['MAE_trieu']:.0f} tr R² {m['R2']:.3f}"

    # ---- train vs validation -------------------------------------------------------------------------
    if "train_val" in parts:
        log("[train_val] final XGBoost, Ridge, unpruned decision tree, default-parameter XGBoost")
        specs = [("xgb_final", "xgb", xgb_params), ("xgb_default", "xgb", bp["xgb"]["global_best"] if "xgb" in bp else xgb_params),
                 ("ridge", "ridge", bp.get("ridge", {}).get("global_best", {"alpha": 10.0})),
                 ("dtree_unpruned", "dtree", {"max_depth": None, "min_samples_leaf": 1}),
                 ("dtree_pruned", "dtree", {"max_depth": 12, "min_samples_leaf": 20})]
        tasks = []
        for name, model, prm in specs:
            for f in range(K):
                Xtr, Xva, ci, ytr, off, w, _ = mats[f]
                tasks.append(delayed(fit_both)(model, prm, Xtr, ytr, Xva, ci, a.seed, thr, np.zeros(len(ytr)), off))
        out = par(tasks)
        rows = []
        i = 0
        for name, model, prm in specs:
            ptr, pva = np.zeros(n), np.zeros(n)
            tr_parts = []
            for f in range(K):
                p_tr, p_va = out[i]
                i += 1
                pva[o_va[f]] = p_va
                tr_parts.append(metrics(y[o_tr[f]], p_tr))
            mv = metrics(y, pva)
            mt = {k: float(np.mean([t[k] for t in tr_parts])) for k in tr_parts[0]}
            rows.append(dict(model=name, params=json.dumps(prm, default=str), split="train", **mt))
            rows.append(dict(model=name, params=json.dumps(prm, default=str), split="validation", **mv))
            log(f"  {name:15s} train {mfmt(mt)} | validation {mfmt(mv)}")
        pd.DataFrame(rows).to_csv(os.path.join(QC, "model_diag_train_val.csv"), index=False)

    # ---- learning curve --------------------------------------------------------------------------------
    if "learning" in parts:
        fracs = [0.1, 0.25, 0.5, 0.75, 1.0]
        log(f"[learning] final XGBoost, share of training houses {fracs}")
        rng = np.random.RandomState(a.seed)
        tasks, meta = [], []
        for fr in fracs:
            for f in range(K):
                Xtr, Xva, ci, ytr, off, w, _ = mats[f]
                g = groups[o_tr[f]]
                ug = pd.unique(g)
                keep_g = set(rng.choice(ug, size=max(1, int(round(fr * len(ug)))), replace=False)) if fr < 1 else set(ug)
                sel = np.where(pd.Series(g).isin(keep_g).values)[0]
                tasks.append(delayed(fit_both)("xgb", xgb_params, Xtr.iloc[sel].reset_index(drop=True), ytr[sel], Xva, ci,
                                               a.seed, thr, np.zeros(len(sel)), off))
                meta.append((fr, f, sel))
        out = par(tasks)
        rows = []
        for fr in fracs:
            pva = np.zeros(n)
            tr_parts, n_rows = [], []
            for (fr2, f, sel), (p_tr, p_va) in zip(meta, out):
                if fr2 != fr:
                    continue
                pva[o_va[f]] = p_va
                tr_parts.append(metrics(y[o_tr[f]][sel], p_tr))
                n_rows.append(len(sel))
            mv = metrics(y, pva)
            mt = {k: float(np.mean([t[k] for t in tr_parts])) for k in tr_parts[0]}
            rows.append(dict(train_share=fr, n_train_rows=int(np.mean(n_rows)), split="train", **mt))
            rows.append(dict(train_share=fr, n_train_rows=int(np.mean(n_rows)), split="validation", **mv))
            log(f"  share {fr:4.2f} ({int(np.mean(n_rows)):5d} rows): train {mfmt(mt)} | validation {mfmt(mv)}")
        pd.DataFrame(rows).to_csv(os.path.join(QC, "model_diag_learning_curve.csv"), index=False)

    # ---- hyper-parameter effects -----------------------------------------------------------------------
    if "hyper" in parts:
        steps = [50, 100, 250, 500, 1000, 1500, 2000, 2500]
        depths = [2, 4, 6, 8, 10, 12]
        log(f"[hyper] number of trees {steps} (prefix predictions) and max_depth {depths}")
        prm_full = dict(xgb_params, n_estimators=max(steps))
        tasks = [delayed(fit_prefix)(prm_full, mats[f][0], mats[f][3], mats[f][1], mats[f][2], a.seed, thr, mats[f][4], steps) for f in range(K)]
        for dep in depths:
            for f in range(K):
                Xtr, Xva, ci, ytr, off, w, _ = mats[f]
                tasks.append(delayed(fit_both)("xgb", dict(xgb_params, max_depth=dep), Xtr, ytr, Xva, ci, a.seed, thr, np.zeros(len(ytr)), off))
        out = par(tasks)
        rows = []
        for k in steps:
            pva = np.zeros(n)
            for f in range(K):
                pva[o_va[f]] = out[f][k]
            mv = metrics(y, pva)
            rows.append(dict(parameter="n_estimators", value=k, split="validation", **mv))
            log(f"  n_estimators {k:5d}: validation {mfmt(mv)}")
        i = K
        for dep in depths:
            pva = np.zeros(n)
            tr_parts = []
            for f in range(K):
                p_tr, p_va = out[i]
                i += 1
                pva[o_va[f]] = p_va
                tr_parts.append(metrics(y[o_tr[f]], p_tr))
            mv = metrics(y, pva)
            mt = {k: float(np.mean([t[k] for t in tr_parts])) for k in tr_parts[0]}
            rows.append(dict(parameter="max_depth", value=dep, split="train", **mt))
            rows.append(dict(parameter="max_depth", value=dep, split="validation", **mv))
            log(f"  max_depth {dep:2d}: train {mfmt(mt)} | validation {mfmt(mv)}")
        pd.DataFrame(rows).to_csv(os.path.join(QC, "model_diag_hyper.csv"), index=False)

    # ---- paired comparison from saved OOF predictions ---------------------------------------------------
    if "paired" in parts:
        log("[paired] per-fold medAPE of the final models from model_oof_round2.parquet")
        oof = pd.read_parquet(os.path.join(QC, "model_oof_round2.parquet"))
        assert (oof.listing_uid.values == d.listing_uid.values).all()
        seeds = sorted({int(c.split("_s")[-1]) for c in oof.columns if c.startswith("r2__final_xgb_s")})
        models = [m for m in ["xgb", "cat", "cat_te", "hgb", "lgbm"] if f"r2__final_{m}_s{seeds[0]}" in oof]
        ens = final["models"]
        per = {m: [] for m in models + ["ensemble"]}
        for s in seeds:
            fid_s = group_folds(groups, K, s)
            P = {m: oof[f"r2__final_{m}_s{s}"].values for m in models}
            P["ensemble"] = np.mean([P[m] for m in ens], 0)
            for f in range(K):
                idx = fid_s == f
                for m in per:
                    per[m].append(metrics(y[idx], P[m][idx])["medAPE"])
        per = pd.DataFrame(per)
        rows = []
        ref = "ensemble"
        for m in models:
            dlt = per[m] - per[ref]
            t = stats.ttest_rel(per[m], per[ref])
            w = stats.wilcoxon(per[m], per[ref])
            rows.append(dict(model=m, reference=ref, n_folds=len(per), medAPE_mean=per[m].mean(), medAPE_sd=per[m].std(ddof=1),
                             ref_mean=per[ref].mean(), diff_mean_pts=dlt.mean() * 100, diff_sd_pts=dlt.std(ddof=1) * 100,
                             folds_worse_than_ref=int((dlt > 0).sum()), t_stat=t.statistic, t_p=t.pvalue, wilcoxon_p=w.pvalue))
            log(f"  {m:7s} vs ensemble: {per[m].mean()*100:.2f}% vs {per[ref].mean()*100:.2f}% | diff {dlt.mean()*100:+.2f} ± {dlt.std(ddof=1)*100:.2f} pts "
                f"| worse in {int((dlt > 0).sum())}/{len(per)} folds | paired t p={t.pvalue:.2g}, Wilcoxon p={w.pvalue:.2g}")
        best = per[models].mean().idxmin()
        for m in models:
            if m == best:
                continue
            dlt = per[m] - per[best]
            t = stats.ttest_rel(per[m], per[best])
            w = stats.wilcoxon(per[m], per[best])
            rows.append(dict(model=m, reference=best, n_folds=len(per), medAPE_mean=per[m].mean(), medAPE_sd=per[m].std(ddof=1),
                             ref_mean=per[best].mean(), diff_mean_pts=dlt.mean() * 100, diff_sd_pts=dlt.std(ddof=1) * 100,
                             folds_worse_than_ref=int((dlt > 0).sum()), t_stat=t.statistic, t_p=t.pvalue, wilcoxon_p=w.pvalue))
        pd.DataFrame(rows).to_csv(os.path.join(QC, "model_diag_paired.csv"), index=False)
        per.to_csv(os.path.join(QC, "model_diag_paired_folds.csv"), index=False)
    log("run_diagnostics done")


if __name__ == "__main__":
    main()
