#!/usr/bin/env python
"""Round 2 - new information sources, measured the same way as stage 4 (dev set, GroupKFold(5) by house group,
3 seeds, median APE). Reference = the stage-4 final feature set (TF-IDF text) with the tuned XGBoost.

steps: ref     reference run (same code path, so later steps are compared like with like)
       weight  sample weights against re-posted houses
       ext     external street / district price priors (tinixai, 1.3 M listings)
       geo     street-centroid coordinates, distance to centre, k-nearest-neighbour price
       emb     PhoBERT / multilingual-e5 embeddings of the description
       combo   all steps that cleared the gain threshold, together (falls back to the best single step)
       tune    random search on the combo features (xgb_wide space)
       final   every GBM on the combo features x seeds, greedy ensemble; NNLS stacking checked on held-out seeds
Outputs: qc/model_round2_results.csv, qc/model_round2_final.json, qc/model_oof_round2.parquet, qc/model_run_round2.log
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import nnls

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.model.data import QC, group_folds, holdout, load  # noqa: E402
from src.model.evaluate import metrics  # noqa: E402
from src.model.extra import Pack2, build_mats2, load_emb, load_ext, load_geo  # noqa: E402
from src.model.features import base_table  # noqa: E402
from src.model.models import fit_predict, sample_configs  # noqa: E402
from src.model.run_compare import kind_of  # noqa: E402
from src.model.text_model import prepare  # noqa: E402

LOGF = None
GBMS = ["xgb", "cat_te", "hgb", "cat", "lgbm"]


def log(*s):
    msg = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in s)
    print(msg, flush=True)
    if LOGF:
        LOGF.write(msg + "\n")
        LOGF.flush()


def fit_task(model, params, Xtr, ytr, Xva, ci, seed, threads, offset, w):
    return fit_predict(model, params, Xtr, ytr, Xva, ci, seed=seed, threads=threads, sample_weight=w) + offset


def main():
    global LOGF
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="ref,weight,ext,geo,emb,combo,tune,final")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n-jobs", type=int, default=5)
    ap.add_argument("--threads-per-fit", type=int, default=4)
    ap.add_argument("--tune-iter", type=int, default=24)
    ap.add_argument("--space", default="xgb_wide")
    ap.add_argument("--min-gain", type=float, default=0.001)
    ap.add_argument("--emb-names", nargs="+", default=["phobert", "e5"])
    a = ap.parse_args()
    steps = set(a.steps.split(","))
    LOGF = open(os.path.join(QC, "model_run_round2.log"), "a")
    log("=" * 80)
    log("run_round2 start", vars(a))

    prev = json.load(open(os.path.join(QC, "model_improve_final.json")))
    bp = json.load(open(os.path.join(QC, "model_compare_best_params.json")))
    model = prev["tuned_model"]
    params = prev["params"][model]
    base_cfg = dict(prev["feature_cfg"])
    base_cfg["native"] = False
    log(f"reference cfg {base_cfg} | {model} {params} | stage-4 final ensemble {prev['medAPE_oof_mean_over_seeds']*100:.2f}%")

    df = load()
    dev, _ = holdout(df)
    d = df.iloc[dev].reset_index(drop=True)
    y = np.log(d.price_vnd.values.astype(float))
    groups = d.house_group_id.values
    n, K = len(d), 5
    X, keys, native, txt = base_table(d)
    ext = load_ext(d) if os.path.exists(os.path.join(QC, "..", "ext_prior.csv")) else None
    geo = load_geo(d) if "geo" in steps or "combo" in steps or "tune" in steps or "final" in steps else None
    emb = {}
    for nm in a.emb_names:
        try:
            emb[nm] = load_emb(d, nm)
        except FileNotFoundError:
            log(f"  embeddings {nm} not found; skipped")
    pack = Pack2(X, keys, native, y, groups, txt, prepare(d), ext=ext, geo=geo, emb=emb, posted=d.posted_date.values)
    if ext is not None:
        log(f"ext prior: street prior on {ext.ext_s_med.notna().mean()*100:.1f}% of dev rows")
    if geo is not None:
        log(f"geo: coordinates on {geo.lat.notna().mean()*100:.1f}% of dev rows; levels {geo.geo_level.value_counts().sort_index().to_dict()}; sources {geo.attrs.get('sources')}")
    o_tr = {(s, f): np.where(group_folds(groups, K, s) != f)[0] for s in a.seeds for f in range(K)}
    o_va = {(s, f): np.where(group_folds(groups, K, s) == f)[0] for s in a.seeds for f in range(K)}
    par = Parallel(n_jobs=a.n_jobs)
    thr = a.threads_per_fit
    rpath = os.path.join(QC, "model_round2_results.csv")
    rows = pd.read_csv(rpath).to_dict("records") if os.path.exists(rpath) else []
    oofp = pd.DataFrame({"listing_uid": d.listing_uid, "y_log": y})

    def record(step, setting, seed, pred, note="", cfg=None):
        m = metrics(y, pred)
        m.update(step=step, setting=setting, seed=seed, note=note, cfg=json.dumps(cfg) if cfg is not None else "")
        rows.append(m)
        oofp[f"r2__{setting}_s{seed}"] = pred
        pd.DataFrame(rows).to_csv(rpath, index=False)
        log(f"  {step:7s} {setting:30s} seed {seed}: medAPE {m['medAPE']*100:.2f}% | ±20% {m['within20']*100:.1f}% | R² {m['R2']:.4f}")
        return m["medAPE"]

    def run_cfg(step, setting, cfg, mdl=model, prm=None, seeds=None, note=""):
        seeds = seeds or a.seeds
        mats = par(delayed(build_mats2)(pack, cfg, o_tr[(s, f)], o_va[(s, f)], s) for s in seeds for f in range(K))
        tasks, idx = [], []
        for (s, f), (Xtr, Xva, ci, ytr, off, w, info) in zip([(s, f) for s in seeds for f in range(K)], mats):
            tasks.append(delayed(fit_task)(mdl, prm or params, Xtr, ytr, Xva, ci, s, thr, off, w))
            idx.append((s, f))
        preds = par(tasks)
        out = {s: np.zeros(n) for s in seeds}
        for (s, f), p in zip(idx, preds):
            out[s][o_va[(s, f)]] = p
        info0 = mats[0][6]
        scores = [record(step, setting, s, out[s], note or f"n_features={info0['n_features']}", cfg=cfg) for s in seeds]
        return float(np.mean(scores)), out, info0

    # ---- reference ------------------------------------------------------------------------------------
    ref_mean = None
    if "ref" in steps:
        ref_mean, _, _ = run_cfg("ref", "ref_stage4", base_cfg)
    else:
        rr = pd.DataFrame(rows)
        ref_mean = float(rr[rr.setting == "ref_stage4"].medAPE.mean())
    log(f"reference: medAPE {ref_mean*100:.2f}%")
    gains, settings = {}, {}

    def try_cfg(step, setting, cfg):
        sc, _, _ = run_cfg(step, setting, cfg)
        gains[setting], settings[setting] = ref_mean - sc, cfg
        log(f"  -> {setting}: {(ref_mean - sc)*100:+.2f} pts vs reference")

    if "weight" in steps:
        log("[weight] sample weights against re-posted houses")
        for mode in ["inv_group", "sqrt_inv_group"]:
            try_cfg("weight", f"w_{mode}", dict(base_cfg, weight=mode))
    if "ext" in steps and ext is not None:
        log("[ext] external price priors")
        try_cfg("ext", "ext_small", dict(base_cfg, ext="small"))
        try_cfg("ext", "ext_all", dict(base_cfg, ext="all"))
    if "extm" in steps and ext is not None and "ext_model_z" in ext.columns:
        log("[extm] external priors + transfer model trained on the external listings")
        try_cfg("ext", "ext_all_model", dict(base_cfg, ext="all_model"))
    if "geo" in steps and geo is not None:
        log("[geo] coordinates / distance / knn price")
        try_cfg("geo", "geo_coords", dict(base_cfg, geo=True))
        try_cfg("geo", "geo_knn", dict(base_cfg, geo=True, knn=[10, 30]))
        if "extknn10_z" in geo.columns:
            try_cfg("geo", "geo_knn_extknn", dict(base_cfg, geo=True, knn=[10, 30], extknn=True))
    if "emb" in steps and emb:
        log("[emb] description embeddings")
        for nm in emb:
            try_cfg("emb", f"emb_{nm}", dict(base_cfg, emb=nm))
            try_cfg("emb", f"emb_{nm}_nopca", dict(base_cfg, emb=nm, emb_pca=0))

    # ---- combination ---------------------------------------------------------------------------------
    # steps measured in an earlier invocation (same results file) take part in the combination as well
    rr = pd.DataFrame(rows)
    if len(rr):
        for setting, grp in rr[rr.step.isin(["weight", "ext", "geo", "emb"]) & (rr.cfg.fillna("") != "")].groupby("setting"):
            if setting not in gains:
                gains[setting] = ref_mean - float(grp.medAPE.mean())
                settings[setting] = json.loads(grp.cfg.iloc[0])
    combo = dict(base_cfg)
    if gains:
        log("[combo] gains (pts): " + ", ".join(f"{k} {v*100:+.2f}" for k, v in sorted(gains.items(), key=lambda kv: -kv[1])))
    def best_of(prefix):
        c = [k for k in gains if k.startswith(prefix)]
        return max(c, key=lambda k: gains[k]) if c else None
    for prefix in ["w_", "ext_", "geo_", "emb_"]:
        b = best_of(prefix)
        if b and gains[b] >= a.min_gain:
            for k, v in settings[b].items():
                if k not in base_cfg or base_cfg[k] != v:
                    combo[k] = v
    if "combo" in steps and combo != base_cfg:
        log(f"[combo] {combo}")
        sc, _, _ = run_cfg("combo", "combo", combo)
        best_single = max(gains, key=lambda k: gains[k])
        if sc > ref_mean - gains[best_single]:
            log(f"  combo ({sc*100:.2f}%) not better than best single step {best_single}; using that")
            combo = dict(settings[best_single])
        # ablation: drop each kept piece once
        kept = [p for p in ["weight", "ext", "geo", "emb"] if combo.get(p)]
        if len(kept) > 1:
            for p in kept:
                c2 = dict(combo)
                c2.pop(p)
                if p == "geo":
                    c2.pop("knn", None)
                    c2.pop("extknn", None)
                if p == "emb":
                    c2.pop("emb_pca", None)
                run_cfg("combo", f"combo_minus_{p}", c2)
    elif "combo" in steps:
        log("[combo] nothing cleared the threshold; combo = reference features")

    # ---- tune -----------------------------------------------------------------------------------------
    tuned = params
    if "tune" in steps:
        log(f"[tune] random search {a.tune_iter} configs ({a.space}) on {model}, inner GroupKFold(3), outer seed {a.seeds[0]}")
        s0 = a.seeds[0]
        cfgs = sample_configs(a.space, a.tune_iter, seed=3)
        inner = []
        for f in range(K):
            tr = o_tr[(s0, f)]
            fid = group_folds(groups[tr], 3, 300 + f)
            for j in range(3):
                inner.append((f, j, tr[fid != j], tr[fid == j]))
        mats = par(delayed(build_mats2)(pack, combo, itr, iva, s0) for (_, _, itr, iva) in inner)
        tasks, meta = [], []
        for (f, j, itr, iva), (Xtr, Xva, ci, ytr, off, w, _) in zip(inner, mats):
            for i, cfg in enumerate(cfgs):
                tasks.append(delayed(fit_task)(model, cfg, Xtr, ytr, Xva, ci, 0, thr, off, w))
                meta.append((f, j, i, iva))
        preds = par(tasks)
        score = np.full((K, len(cfgs), 3), np.nan)
        for (f, j, i, iva), p in zip(meta, preds):
            score[f, i, j] = metrics(y[iva], p)["medAPE"]
        gmean = score.mean((0, 2))
        order = np.argsort(gmean)
        log("  top-5 configs (inner medAPE): " + "; ".join(f"{gmean[i]*100:.2f}% {cfgs[i]}" for i in order[:5]))
        tuned = cfgs[int(order[0])]
        sc_t, _, _ = run_cfg("tune", "tuned_combo", combo, prm=tuned)
        sc_o, _, _ = run_cfg("tune", "stage4params_combo", combo, prm=params)
        if sc_t > sc_o:
            log("  tuned params not better on the outer folds; keeping stage-4 params")
            tuned = params

    # ---- final ----------------------------------------------------------------------------------------
    if "final" in steps:
        log("[final] all GBMs on the combo features")
        preds = {}
        for mdl in [m for m in GBMS if m in bp]:
            prm = tuned if mdl == model else bp[mdl]["global_best"]
            cfg = dict(combo, native=(kind_of(mdl) == "native"))
            _, out, _ = run_cfg("final", f"final_{mdl}", cfg, mdl=mdl, prm=prm)
            preds[mdl] = out
        single = {m: np.mean([metrics(y, preds[m][s])["medAPE"] for s in a.seeds]) for m in preds}
        order = sorted(single, key=single.get)
        best_set, best_sc = None, 1.0
        for k in range(1, len(order) + 1):
            sub = order[:k]
            sc = [record("final", f"ens_top{k}", s, np.mean([preds[m][s] for m in sub], 0), note=",".join(sub)) for s in a.seeds]
            if np.mean(sc) < best_sc:
                best_set, best_sc = sub, float(np.mean(sc))
        # NNLS stacking weights: fit on one seed's OOF, score on the other seeds
        stack_sc, wts = [], []
        for s in a.seeds:
            A = np.c_[[preds[m][s] for m in order]].T
            w, _ = nnls(A, y)
            w = w / w.sum()
            wts.append(w)
            for s2 in a.seeds:
                if s2 != s:
                    stack_sc.append(metrics(y, np.c_[[preds[m][s2] for m in order]].T @ w)["medAPE"])
        w_mean = np.mean(wts, 0)
        log(f"  NNLS weights (mean over seeds): " + ", ".join(f"{m} {w:.2f}" for m, w in zip(order, w_mean))
            + f" -> medAPE on other seeds {np.mean(stack_sc)*100:.2f}% vs best mean ensemble {best_sc*100:.2f}%")
        use_stack = np.mean(stack_sc) < best_sc - a.min_gain
        p_all = np.mean([preds[m][s] for m in best_set for s in a.seeds], 0)
        sc_all = record("final", "ens_best_seedavg", 0, p_all, note=",".join(best_set) + " x seeds")
        final = dict(models=best_set, params={m: (tuned if m == model else bp[m]["global_best"]) for m in best_set},
                     feature_cfg=combo, medAPE_oof_mean_over_seeds=best_sc, medAPE_oof_seedavg=sc_all,
                     reference_stage4_single=float(ref_mean), reference_stage4_ensemble=prev["medAPE_oof_mean_over_seeds"],
                     tuned_model=model, stacking=dict(order=order, weights=[float(x) for x in w_mean],
                                                      medAPE_other_seeds=float(np.mean(stack_sc)), used=bool(use_stack)),
                     round="r3")
        with open(os.path.join(QC, "model_round2_final.json"), "w") as fh:
            json.dump(final, fh, indent=1, ensure_ascii=False, default=str)
        log(f"  best ensemble {best_set}: medAPE {best_sc*100:.2f}% (per-seed mean), {sc_all*100:.2f}% seed-avg; "
            f"stage-4 ensemble {prev['medAPE_oof_mean_over_seeds']*100:.2f}%")

    oofp.to_parquet(os.path.join(QC, "model_oof_round2.parquet"), index=False)
    log("run_round2 done")


if __name__ == "__main__":
    main()
