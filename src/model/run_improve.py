#!/usr/bin/env python
"""Stage 4 - push medAPE down. Every step is an out-of-fold experiment on the dev set (GroupKFold(5) by house
group, 3 seeds); a step is kept for the combination only if it improves the mean medAPE by >= 0.1 point.

steps: ensemble  average the stage-1 models' OOF predictions (free)
       street    street-level target encodings (shrunk towards ward / district)
       text      TF-IDF + Ridge on price-masked title+description -> one residual feature (+ optional SVD)
       target    predict log(price/m2) instead of log(price)
       combo     everything that helped, together
       tune      bigger random search on the combo feature set
       final     tuned winner + the other GBMs on the combo features, averaged over models and seeds
Outputs: qc/model_improve_results.csv, qc/model_improve_final.json, qc/model_improve_text_terms.json,
OOF columns appended to qc/model_oof_predictions.parquet, qc/model_run_improve.log.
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
from src.model.features import DEFAULT_TE, FeatureBuilder, base_table  # noqa: E402
from src.model.models import fit_predict, sample_configs  # noqa: E402
from src.model.run_compare import kind_of  # noqa: E402
from src.model.text_model import TextFeature, prepare  # noqa: E402

LOGF = None
GBMS = ["hgb", "lgbm", "xgb", "cat", "cat_te"]


def log(*s):
    msg = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in s)
    print(msg, flush=True)
    if LOGF:
        LOGF.write(msg + "\n")
        LOGF.flush()


class Pack:
    """Everything a worker needs to build one fold's matrices."""

    def __init__(self, X, keys, native, y, groups, txt, texts):
        self.X, self.keys, self.native, self.y, self.groups, self.txt, self.texts = X, keys, native, y, groups, txt, texts


def build_mats(pack, cfg, tr, va, seed):
    """cfg: te_levels, te_smooth, text (None|'ridge'|'ridge_svd'), target ('price'|'ppm2'), native (bool)."""
    fb = FeatureBuilder(pack.X, pack.keys, pack.native, pack.y, pack.groups, pack.txt,
                        te_levels=cfg.get("te_levels"), te_smooth=cfg.get("te_smooth", 10.0),
                        native_cats=cfg.get("native", False))
    Xtr, Xva, ci, info = fb.build(tr, va, seed)
    z = pack.y - pack.X["log_area"].values
    if cfg.get("text"):
        if "te_ward" in Xtr:
            resid = z[tr] - Xtr["te_ward"].values
        elif "te_district" in Xtr:
            resid = z[tr] - Xtr["te_district"].values
        else:  # native cats: use ward encoding computed on the side
            side = FeatureBuilder(pack.X, pack.keys, pack.native, pack.y, pack.groups, pack.txt).te_oof(tr, seed)
            resid = z[tr] - side["te_ward"].values
        tf = TextFeature(pack.texts, pack.groups, n_svd=20 if cfg["text"] == "ridge_svd" else 0, seed=seed)
        ctr, cap, tinfo = tf.build(tr, va, resid)
        Xtr, Xva = pd.concat([Xtr, ctr], axis=1), pd.concat([Xva, cap], axis=1)
        info["text"] = tinfo
    if cfg.get("target") == "ppm2":
        ytr, offset = z[tr], pack.X["log_area"].values[va]
    else:
        ytr, offset = pack.y[tr], np.zeros(len(va))
    return Xtr, Xva, ci, ytr, offset, info


def fit_task(model, params, Xtr, ytr, Xva, ci, seed, threads, offset):
    return fit_predict(model, params, Xtr, ytr, Xva, ci, seed=seed, threads=threads) + offset


def main():
    global LOGF
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="ensemble,street,text,target,combo,tune,final")
    ap.add_argument("--model", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n-jobs", type=int, default=5)
    ap.add_argument("--threads-per-fit", type=int, default=4)
    ap.add_argument("--tune-iter", type=int, default=30)
    ap.add_argument("--space", default=None, help="sampling space for --steps tune, e.g. xgb_wide (default: the model's own)")
    ap.add_argument("--round", default="", help="label added to result settings, e.g. r2")
    ap.add_argument("--min-gain", type=float, default=0.001, help="keep a step if mean medAPE drops by this (0.001 = 0.1 pt)")
    a = ap.parse_args()
    steps = set(a.steps.split(","))
    LOGF = open(os.path.join(QC, "model_run_improve.log"), "a")
    log("=" * 80)
    log("run_improve start", vars(a))

    res = pd.read_csv(os.path.join(QC, "model_compare_results.csv"))
    with open(os.path.join(QC, "model_compare_best_params.json")) as fh:
        bp = json.load(fh)
    gb = res[res.variant == "gbest"].groupby("model").medAPE.mean().sort_values()
    winner = gb.index[0]
    te_models = [m for m in gb.index if kind_of(m) == "te" and m != "ridge"]
    model = a.model or (winner if kind_of(winner) == "te" else te_models[0])  # feature experiments need the TE kind
    params = bp[model]["global_best"]
    log(f"stage-1 ranking: " + ", ".join(f"{k} {v*100:.2f}%" for k, v in gb.items()))
    log(f"feature experiments on {model} with {params}")
    oofp = pd.read_parquet(os.path.join(QC, "model_oof_predictions.parquet"))

    df = load()
    dev, _ = holdout(df)
    d = df.iloc[dev].reset_index(drop=True)
    assert (oofp.listing_uid.values == d.listing_uid.values).all()
    y = np.log(d.price_vnd.values.astype(float))
    groups = d.house_group_id.values
    n, K = len(d), 5
    X, keys, native, txt = base_table(d)
    texts = prepare(d)
    pack = Pack(X, keys, native, y, groups, txt, texts)
    o_tr = {(s, f): np.where(group_folds(groups, K, s) != f)[0] for s in a.seeds for f in range(K)}
    o_va = {(s, f): np.where(group_folds(groups, K, s) == f)[0] for s in a.seeds for f in range(K)}
    par = Parallel(n_jobs=a.n_jobs)
    thr = a.threads_per_fit
    rpath = os.path.join(QC, "model_improve_results.csv")
    rows = pd.read_csv(rpath).to_dict("records") if os.path.exists(rpath) else []
    base_cfg = dict(te_levels=DEFAULT_TE, te_smooth=10.0, text=None, target="price", native=False)
    fpath = os.path.join(QC, "model_improve_final.json")
    prev_final = json.load(open(fpath)) if os.path.exists(fpath) else None
    ref = {s: oofp[f"{model}__gbest_s{s}"].values for s in a.seeds}
    ref_mean = np.mean([metrics(y, ref[s])["medAPE"] for s in a.seeds])
    log(f"reference ({model} gbest, standard features): medAPE {ref_mean*100:.2f}%")

    def record(step, setting, seed, pred, note=""):
        setting = f"{setting}{('_' + a.round) if a.round else ''}"
        m = metrics(y, pred)
        m.update(step=step, setting=setting, seed=seed, note=note)
        rows.append(m)
        oofp[f"imp__{setting}_s{seed}"] = pred
        pd.DataFrame(rows).to_csv(rpath, index=False)
        log(f"  {step:8s} {setting:28s} seed {seed}: medAPE {m['medAPE']*100:.2f}% | ±20% {m['within20']*100:.1f}% | R² {m['R2']:.4f}")
        return m["medAPE"]

    def run_cfg(step, setting, cfg, mdl=model, prm=None, seeds=None, note=""):
        """Build matrices for all folds in parallel, then fit in parallel. Returns mean medAPE over seeds."""
        seeds = seeds or a.seeds
        mats = par(delayed(build_mats)(pack, cfg, o_tr[(s, f)], o_va[(s, f)], s) for s in seeds for f in range(K))
        tasks, idx = [], []
        for (s, f), (Xtr, Xva, ci, ytr, off, info) in zip([(s, f) for s in seeds for f in range(K)], mats):
            tasks.append(delayed(fit_task)(mdl, prm or params, Xtr, ytr, Xva, ci, s, thr, off))
            idx.append((s, f))
        preds = par(tasks)
        out = {s: np.zeros(n) for s in seeds}
        for (s, f), p in zip(idx, preds):
            out[s][o_va[(s, f)]] = p
        info0 = mats[0][5]
        scores = [record(step, setting, s, out[s], note or f"n_features={info0['n_features']}") for s in seeds]
        return float(np.mean(scores)), out, info0

    gains = {}

    # ---- ensemble of stage-1 models ------------------------------------------------------------
    if "ensemble" in steps:
        log("[ensemble] averaging stage-1 OOF predictions")
        avail = [m for m in GBMS if all(f"{m}__gbest_s{s}" in oofp for s in a.seeds)]
        order = [m for m in gb.index if m in avail]
        for s in a.seeds:
            P = {m: oofp[f"{m}__gbest_s{s}"].values for m in avail}
            record("ensemble", "mean_all_gbm", s, np.mean([P[m] for m in avail], 0), note=",".join(avail))
            for k in (2, 3):
                if len(order) >= k:
                    record("ensemble", f"mean_top{k}", s, np.mean([P[m] for m in order[:k]], 0), note=",".join(order[:k]))
        for m in avail:  # seed-averaging of one model (each seed is OOF for every row)
            record("ensemble", f"seedavg_{m}", 0, np.mean([oofp[f"{m}__gbest_s{s}"].values for s in a.seeds], 0), note="mean over seeds")

    # ---- street encodings -------------------------------------------------------------------------
    if "street" in steps:
        log("[street] street-level target encodings")
        for setting, levels, sm in [("street_in_ward_m30", DEFAULT_TE + ["street"], {"default": 10.0, "street": 30.0}),
                                    ("street_in_district_m30", DEFAULT_TE + ["street_d"], {"default": 10.0, "street_d": 30.0}),
                                    ("street_both_m30", DEFAULT_TE + ["street", "street_d"], {"default": 10.0, "street": 30.0, "street_d": 30.0}),
                                    ("street_in_ward_m10", DEFAULT_TE + ["street"], {"default": 10.0, "street": 10.0})]:
            sc, _, _ = run_cfg("street", setting, dict(base_cfg, te_levels=levels, te_smooth=sm))
            gains[setting] = ref_mean - sc

    # ---- text ---------------------------------------------------------------------------------
    if "text" in steps:
        log("[text] TF-IDF + Ridge residual feature")
        terms = {}
        for setting, mode in [("text_ridge", "ridge"), ("text_ridge_svd20", "ridge_svd")]:
            sc, _, info = run_cfg("text", setting, dict(base_cfg, text=mode))
            gains[setting] = ref_mean - sc
            terms[setting] = info.get("text", {})
            log(f"  top + terms: {info.get('text', {}).get('top_pos', [])[:15]}")
            log(f"  top - terms: {info.get('text', {}).get('top_neg', [])[:15]}")
        with open(os.path.join(QC, "model_improve_text_terms.json"), "w") as fh:
            json.dump(terms, fh, ensure_ascii=False, indent=1)

    # ---- target on price per m2 ------------------------------------------------------------------
    if "target" in steps:
        log("[target] predict log(price/m2) + log area")
        sc, _, _ = run_cfg("target", "target_ppm2", dict(base_cfg, target="ppm2"))
        gains["target_ppm2"] = ref_mean - sc

    # ---- combination -----------------------------------------------------------------------------
    combo = dict(base_cfg)
    if not gains and prev_final:  # a later round that only re-tunes: start from the feature set already chosen
        combo = dict(prev_final["feature_cfg"])
        combo.pop("native", None)
        combo["native"] = False
        params = prev_final["params"].get(model, params)
        log(f"[combo] no feature steps this round; using the stored feature cfg {combo} and params {params}")
    if gains:
        log("[combo] gains vs reference (pts): " + ", ".join(f"{k} {v*100:+.2f}" for k, v in gains.items()))
    street_best = max([k for k in gains if k.startswith("street")], key=lambda k: gains[k], default=None)
    if street_best and gains[street_best] >= a.min_gain:
        lv = {"street_in_ward_m30": (DEFAULT_TE + ["street"], {"default": 10.0, "street": 30.0}),
              "street_in_district_m30": (DEFAULT_TE + ["street_d"], {"default": 10.0, "street_d": 30.0}),
              "street_both_m30": (DEFAULT_TE + ["street", "street_d"], {"default": 10.0, "street": 30.0, "street_d": 30.0}),
              "street_in_ward_m10": (DEFAULT_TE + ["street"], {"default": 10.0, "street": 10.0})}[street_best]
        combo.update(te_levels=lv[0], te_smooth=lv[1])
    text_best = max([k for k in gains if k.startswith("text")], key=lambda k: gains[k], default=None)
    if text_best and gains[text_best] >= a.min_gain:
        combo["text"] = "ridge_svd" if text_best.endswith("svd20") else "ridge"
    if gains.get("target_ppm2", 0) >= a.min_gain:
        combo["target"] = "ppm2"
    if "combo" in steps and combo != base_cfg:
        log(f"[combo] {combo}")
        sc, _, _ = run_cfg("combo", "combo", combo)
        if sc > ref_mean - a.min_gain:
            log("  combo not better than the best single step; keeping the best single step instead")
            best_single = max(gains, key=lambda k: gains[k])
            if best_single.startswith("street"):
                combo = dict(base_cfg, te_levels=lv[0], te_smooth=lv[1])
            elif best_single.startswith("text"):
                combo = dict(base_cfg, text="ridge_svd" if best_single.endswith("svd20") else "ridge")
            else:
                combo = dict(base_cfg, target="ppm2")
    elif "combo" in steps:
        log("[combo] no step cleared the gain threshold; combo = standard features")

    # ---- re-tune on the combo features -----------------------------------------------------------
    tuned = params
    if "tune" in steps:
        log(f"[tune] random search {a.tune_iter} configs on {model}, inner GroupKFold(3) inside each outer fold (seed 0)")
        s0 = a.seeds[0]
        cfgs = sample_configs(a.space or model, a.tune_iter, seed=1 if not a.space else 2)
        inner = []
        for f in range(K):
            tr = o_tr[(s0, f)]
            fid = group_folds(groups[tr], 3, 300 + f)
            for j in range(3):
                inner.append((f, j, tr[fid != j], tr[fid == j]))
        mats = par(delayed(build_mats)(pack, combo, itr, iva, s0) for (_, _, itr, iva) in inner)
        tasks, meta = [], []
        for (f, j, itr, iva), (Xtr, Xva, ci, ytr, off, _) in zip(inner, mats):
            for i, cfg in enumerate(cfgs):
                tasks.append(delayed(fit_task)(model, cfg, Xtr, ytr, Xva, ci, 0, thr, off))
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
        sc_o, _, _ = run_cfg("tune", "stage1params_combo", combo, prm=params)
        if sc_t > sc_o:
            log("  tuned params not better than stage-1 params on the outer folds; keeping stage-1 params")
            tuned = params

    # ---- final ensemble --------------------------------------------------------------------------
    final = {}
    if "final" in steps:
        log("[final] all GBMs on the combo features, averaged over models and seeds")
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
            sc = []
            for s in a.seeds:
                p = np.mean([preds[m][s] for m in sub], 0)
                sc.append(record("final", f"ens_top{k}", s, p, note=",".join(sub)))
            if np.mean(sc) < best_sc:
                best_set, best_sc = sub, float(np.mean(sc))
        p_all = np.mean([preds[m][s] for m in best_set for s in a.seeds], 0)
        sc_all = record("final", "ens_best_seedavg", 0, p_all, note=",".join(best_set) + " x seeds")
        final = dict(models=best_set, params={m: (tuned if m == model else bp[m]["global_best"]) for m in best_set},
                     feature_cfg=combo, medAPE_oof_mean_over_seeds=best_sc, medAPE_oof_seedavg=sc_all,
                     reference_single=float(ref_mean), tuned_model=model, round=a.round)
        if prev_final and prev_final.get("medAPE_oof_mean_over_seeds", 1) <= best_sc:
            log(f"  previous final ({prev_final['medAPE_oof_mean_over_seeds']*100:.2f}%) is not worse; keeping it, this round saved as model_improve_final_{a.round or 'alt'}.json")
            with open(os.path.join(QC, f"model_improve_final_{a.round or 'alt'}.json"), "w") as fh:
                json.dump(final, fh, indent=1, ensure_ascii=False, default=str)
        else:
            with open(fpath, "w") as fh:
                json.dump(final, fh, indent=1, ensure_ascii=False, default=str)
        log(f"  best ensemble {best_set}: medAPE {best_sc*100:.2f}% (per-seed mean), {sc_all*100:.2f}% with seed averaging; "
            f"reference single model {ref_mean*100:.2f}%")

    oofp[["listing_uid", "y_log"] + [c for c in oofp.columns if c.startswith("imp__")]].to_parquet(
        os.path.join(QC, "model_oof_improve.parquet"), index=False)
    with open(os.path.join(QC, "model_run_log.md"), "a") as fh:
        fh.write(f"\n## run_improve {time.strftime('%Y-%m-%d %H:%M')} steps={sorted(steps)}\n\n")
        fh.write(f"reference {model}: {ref_mean*100:.2f}% | gains: {json.dumps({k: round(v*100, 2) for k, v in gains.items()})}\n\n")
        if final:
            fh.write(f"final: {final['models']} medAPE {final['medAPE_oof_mean_over_seeds']*100:.2f}% | features {final['feature_cfg']}\n")
    log("run_improve done")


if __name__ == "__main__":
    main()
