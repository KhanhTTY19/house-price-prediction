#!/usr/bin/env python
"""Stage 5 - the one and only evaluation on the held-out test set (15% of house groups, never used before).

Configuration is read from qc/model_improve_final.json (models, params, feature cfg) when it exists, otherwise
from the stage-1 winner with standard features. Every model is fitted on the full dev set with 3 seeds; test
predictions are averaged. Reported: point metrics, breakdowns, price segments (3 / 10 ty), 80 % interval coverage
(raw q10/q90 and CQR-calibrated on dev), and - clearly labelled as secondary - the tail-weighted variant chosen on
dev by run_post (B1).
Outputs: qc/model_holdout_results.csv, qc/model_holdout_breakdown.csv, qc/model_holdout_segments.csv,
qc/model_holdout_predictions.csv, data/processed/model_final.joblib.

Demo condition (round 3): when the final features use the listing's OWN coordinates, a listing typed into the demo
has none, so the test rows are also scored with coordinates derived from the address only, from tables the demo can
ship: (a) the median own coordinate of the dev listings on the same street (else the old street centroid, else the
ward / district median of the dev listings), (b) the round-2 address-based coordinate, (c) no coordinates.
The same fitted models score every variant (dev features do not change). Output: qc/model_holdout_demo_geo{tag}.csv
"""
import argparse
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.model.data import PROC, QC, group_folds, holdout, load  # noqa: E402
from src.model.evaluate import coverage, error_breakdown, metrics  # noqa: E402
from src.model.extra import (Pack2, address_coords, build_mats2, geo_for_cfg, geo_source_of, load_aux, load_ext,  # noqa: E402
                              load_geo_sources, with_coords)
from src.model.features import DEFAULT_TE, base_table  # noqa: E402
from src.model.models import fit_predict  # noqa: E402
from src.model.run_compare import kind_of  # noqa: E402
from src.model.run_improve import Pack, build_mats  # noqa: E402
from src.model.text_model import prepare  # noqa: E402

LOGF = None
SEG_FIXED = (3e9, 10e9)
SEG_NAMES = ["low", "mid", "high"]


def log(*s):
    msg = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in s)
    print(msg, flush=True)
    if LOGF:
        LOGF.write(msg + "\n")
        LOGF.flush()


def _fit(model, params, Xtr, ytr, Xte, ci, seed, threads, offset, sw=None, quantile=None):
    p, m = fit_predict(model, params, Xtr, ytr, Xte, ci, seed=seed, threads=threads, sample_weight=sw,
                       quantile=quantile, return_model=True)
    return p + offset, m


def main():
    global LOGF
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n-jobs", type=int, default=5)
    ap.add_argument("--threads-per-fit", type=int, default=4)
    ap.add_argument("--final", default=os.path.join(QC, "model_improve_final.json"), help="final config json")
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. _r3 (second test evaluation)")
    a = ap.parse_args()
    tag = a.tag
    LOGF = open(os.path.join(QC, "model_run_holdout.log"), "a")
    log("=" * 80)
    log("run_holdout start", vars(a))

    # ---- configuration decided on dev ------------------------------------------------------------
    with open(os.path.join(QC, "model_compare_best_params.json")) as fh:
        bp = json.load(fh)
    fpath = a.final
    if os.path.exists(fpath):
        with open(fpath) as fh:
            final = json.load(fh)
        models, params, cfg = final["models"], final["params"], final["feature_cfg"]
        tuned_model = final.get("tuned_model", models[0])
    else:
        res = pd.read_csv(os.path.join(QC, "model_compare_results.csv"))
        w = res[res.variant == "gbest"].groupby("model").medAPE.mean().idxmin()
        models, params, cfg, tuned_model = [w], {w: bp[w]["global_best"]}, dict(te_levels=DEFAULT_TE, te_smooth=10.0, text=None, target="price"), w
    alpha = 0.0
    wpath = os.path.join(QC, "model_weights_sweep.csv")
    if os.path.exists(wpath):
        sw = pd.read_csv(wpath).groupby("alpha")[["medAPE", "tail_bias_abs"]].mean()
        ok = sw[sw.tail_bias_abs <= 30]
        if not ok.empty and ok.index.max() > 0:
            alpha = float(ok.medAPE.idxmin())
    log(f"models {models} | feature cfg {cfg} | secondary tail-weight alpha={alpha}")

    # ---- data: fit on all dev rows, predict the test rows ---------------------------------------------
    df = load()
    dev, test = holdout(df)
    y = np.log(df.price_vnd.values.astype(float))
    X, keys, native, txt = base_table(df)
    texts = prepare(df) if cfg.get("text") else np.array([""] * len(df), dtype=object)
    r2 = any(cfg.get(k) for k in ("ext", "geo", "poster"))
    if r2:
        pack = Pack2(X, keys, native, y, df.split_group.values, txt, texts,
                     ext=load_ext(df) if cfg.get("ext") else None, geo=geo_for_cfg(df, cfg), aux=load_aux(df))
        if cfg.get("geo"):
            for nm, g in pack.geo.items():
                log(f"geo[{nm}] on all rows: {g.attrs.get('sources')}; levels {g.geo_level.value_counts().sort_index().to_dict()}")

        def bm(pk, c, tr, ap_, seed):
            Xtr_, Xap_, ci_, ytr_, off_, w_, info_ = build_mats2(pk, c, tr, ap_, seed)
            info_["sample_weight"] = w_
            return Xtr_, Xap_, ci_, ytr_, off_, info_
    else:
        pack = Pack(X, keys, native, y, df.split_group.values, txt, texts)
        bm = build_mats
    yte = y[test]
    dte = df.iloc[test].reset_index(drop=True)
    par = Parallel(n_jobs=a.n_jobs)
    thr = a.threads_per_fit

    mats = {}
    for mdl in models:
        k = kind_of(mdl)
        if k not in mats:
            mats[k] = bm(pack, dict(cfg, native=(k == "native")), dev, test, 0)
    log("feature matrices built: " + ", ".join(f"{k}: {v[0].shape[1]} cols" for k, v in mats.items()))

    # demo-condition coordinate variants for the test rows (only when the features use own coordinates)
    variants = {}
    src = geo_source_of(cfg)
    if r2 and src is not None and src != "old":
        old = load_geo_sources(df, ["old"])["old"]
        ref = pack.geo["new_fb"] if "new_fb" in pack.geo else pack.geo[src]
        la, lo_, lv = address_coords(df, dev, test, ref, old)
        variants["address: dev street median, else old street centroid, else ward/district"] = (la, lo_, lv)
        variants["address: round-2 street centroid (old method)"] = (old.lat.values[test], old.lon.values[test], old.geo_level.values[test])
        variants["no coordinates"] = (np.full(len(test), np.nan), np.full(len(test), np.nan), np.full(len(test), 5))
    var_te = {k: [] for k in mats}
    for vname, (la, lo_, lv) in variants.items():
        pk = Pack2(X, keys, native, y, pack.groups, txt, texts, ext=pack.ext, geo=with_coords(pack.geo, test, la, lo_, lv, "demo"), aux=pack.aux)
        for k in mats:
            Xte_v = bm(pk, dict(cfg, native=(k == "native")), dev, test, 0)[1]
            assert list(Xte_v.columns) == list(mats[k][1].columns)
            var_te[k].append(Xte_v)
        log(f"demo variant '{vname}': coordinates on {np.isfinite(la).mean()*100:.1f}% of test rows; "
            f"median shift vs stored {np.nanmedian(np.hypot(la - df.latitude.values[test], lo_ - df.longitude.values[test])) * 111:.2f} km")
    nv = len(variants)

    tasks, meta = [], []
    for mdl in models:
        Xtr, Xte, ci, ytr, off, info = mats[kind_of(mdl)]
        sw0 = info.get("sample_weight")
        Xte_all = pd.concat([Xte.reset_index(drop=True)] + [v.reset_index(drop=True) for v in var_te[kind_of(mdl)]], ignore_index=True) if nv else Xte
        off_all = np.tile(off, nv + 1) if nv and np.ndim(off) else off
        for s in a.seeds:
            tasks.append(delayed(_fit)(mdl, params[mdl], Xtr, ytr, Xte_all, ci, s, thr, off_all, sw0))
            meta.append(("point", mdl, s))
            if alpha > 0:
                tasks.append(delayed(_fit)(mdl, params[mdl], Xtr, ytr, Xte, ci, s, thr, off,
                                           (1 + alpha * np.abs(ytr - np.median(ytr))) * (sw0 if sw0 is not None else 1.0)))
                meta.append(("weighted", mdl, s))
    # quantile models for the interval (tuned model, 3 seeds)
    Xtr, Xte, ci, ytr, off, info = mats[kind_of(tuned_model)]
    sw0 = info.get("sample_weight")
    for s in a.seeds:
        for q in (0.1, 0.9):
            tasks.append(delayed(_fit)(tuned_model, params[tuned_model], Xtr, ytr, Xte, ci, s, thr, off, sw0, q))
            meta.append((f"q{q}", tuned_model, s))
    # CQR calibration scores from grouped 5-fold OOF on dev (quantile models, seed 0)
    fid = group_folds(pack.groups[dev], 5, 500)
    cal_mats = par(delayed(bm)(pack, dict(cfg, native=(kind_of(tuned_model) == "native")), dev[fid != f], dev[fid == f], 0) for f in range(5))
    for f, (Xa, Xb, cia, ya, offb, infoa) in enumerate(cal_mats):
        for q in (0.1, 0.9):
            tasks.append(delayed(_fit)(tuned_model, params[tuned_model], Xa, ya, Xb, cia, 0, thr, offb, infoa.get("sample_weight"), q))
            meta.append((f"cal{q}", f, 0))
    log(f"fitting {len(tasks)} models")
    out = par(tasks)

    preds, fitted = {}, {}
    cal = {0.1: np.zeros(len(dev)), 0.9: np.zeros(len(dev))}
    var_preds = {}
    for (kind, mdl, s), (p, m) in zip(meta, out):
        if kind.startswith("cal"):
            cal[float(kind[3:])][fid == mdl] = p
        else:
            if kind == "point" and nv:
                blocks = np.split(np.asarray(p), nv + 1)
                p = blocks[0]
                for j, vname in enumerate(variants):
                    var_preds[(vname, mdl, s)] = blocks[j + 1]
            preds[(kind, mdl, s)] = p
            fitted[(kind, mdl, s)] = m
    score = np.maximum(cal[0.1] - y[dev], y[dev] - cal[0.9])
    k = int(np.ceil((len(dev) + 1) * 0.8))
    qhat = float(np.sort(score)[min(k, len(dev)) - 1])
    # binned CQR: calibrate separately by predicted-price bin (coverage is worst at both tails)
    mid_dev = (cal[0.1] + cal[0.9]) / 2
    edges = np.quantile(mid_dev, [0.1, 0.3, 0.7, 0.9])
    bin_dev = np.digitize(mid_dev, edges)
    qhat_bin = {}
    for b in range(5):
        sb = np.sort(score[bin_dev == b])
        kb = int(np.ceil((len(sb) + 1) * 0.8))
        qhat_bin[b] = float(sb[min(kb, len(sb)) - 1])

    # ---- results ---------------------------------------------------------------------------------
    rows = []
    ens = np.mean([preds[("point", m, s)] for m in models for s in a.seeds], 0)
    rows.append(dict(setting="PRIMARY ensemble (models x seeds)", n_test=len(test), **metrics(yte, ens)))
    for m in models:
        pm = np.mean([preds[("point", m, s)] for s in a.seeds], 0)
        rows.append(dict(setting=f"single {m} (seed avg)", n_test=len(test), **metrics(yte, pm)))
    if alpha > 0:
        ensw = np.mean([preds[("weighted", m, s)] for m in models for s in a.seeds], 0)
        rows.append(dict(setting=f"SECONDARY tail-weighted alpha={alpha}", n_test=len(test), **metrics(yte, ensw)))
    if nv:
        vrows = [dict(condition="test coordinates as stored (the test condition)", **metrics(yte, ens))]
        for vname, (la, _, _) in variants.items():
            pv = np.mean([var_preds[(vname, m, s)] for m in models for s in a.seeds], 0)
            vrows.append(dict(condition=vname, coords_share=float(np.isfinite(la).mean()), **metrics(yte, pv)))
            rows.append(dict(setting=f"DEMO-CONDITION coordinates: {vname}", n_test=len(test), **metrics(yte, pv)))
        vt = pd.DataFrame(vrows)
        vt.to_csv(os.path.join(QC, f"model_holdout_demo_geo{tag}.csv"), index=False)
        log("demo-condition coordinates:\n" + vt[["condition", "medAPE", "within20", "R2"]].round(4).to_string(index=False))
    lo = np.mean([preds[("q0.1", tuned_model, s)] for s in a.seeds], 0)
    hi = np.mean([preds[("q0.9", tuned_model, s)] for s in a.seeds], 0)
    cv_raw, cv_cqr = coverage(yte, lo, hi), coverage(yte, lo - qhat, hi + qhat)
    bin_te = np.digitize((lo + hi) / 2, edges)
    qb = np.array([qhat_bin[b] for b in bin_te])
    cv_bin = coverage(yte, lo - qb, hi + qb)
    rows.append(dict(setting="interval 80% raw q10/q90", n_test=len(test), **cv_raw))
    rows.append(dict(setting=f"interval 80% CQR (qhat={qhat:.4f} log)", n_test=len(test), **cv_cqr))
    rows.append(dict(setting="interval 80% CQR binned by predicted price (5 bins)", n_test=len(test), **cv_bin))
    dec_te = pd.qcut(np.exp(yte), 10, labels=[f"D{i}" for i in range(1, 11)])
    cov_dec = pd.DataFrame({"decile": dec_te, "raw": (yte >= lo) & (yte <= hi), "cqr": (yte >= lo - qhat) & (yte <= hi + qhat),
                            "cqr_binned": (yte >= lo - qb) & (yte <= hi + qb)}).groupby("decile", observed=True).mean()
    cov_dec.to_csv(os.path.join(QC, f"model_holdout_interval_by_decile{tag}.csv"))
    log("interval coverage by decile:\n" + cov_dec.round(3).to_string())
    rt = pd.DataFrame(rows)
    rt.to_csv(os.path.join(QC, f"model_holdout_results{tag}.csv"), index=False)
    log("holdout results:\n" + rt.round(4).to_string(index=False))

    eb = error_breakdown(dte, yte, ens)
    if alpha > 0:
        ebw = error_breakdown(dte, yte, ensw)
        ebw.insert(0, "setting", "secondary_weighted")
        eb.insert(0, "setting", "primary")
        eb = pd.concat([eb, ebw])
    eb.to_csv(os.path.join(QC, f"model_holdout_breakdown{tag}.csv"), index=False)
    log("bias by decile (primary): " + " ".join(f"{r.group}:{r.bias_med_pct:+.0f}%" for r in eb[(eb.dimension == "price_decile") & (eb.get("setting", "primary") == "primary")].itertuples()))

    true = np.digitize(np.exp(yte), SEG_FIXED)
    pred = np.digitize(np.exp(ens), SEG_FIXED)
    cm = confusion_matrix(true, pred, labels=[0, 1, 2])
    f1 = f1_score(true, pred, average=None, labels=[0, 1, 2])
    seg = pd.DataFrame([dict(method="from_predicted_price", cuts="3/10 ty", accuracy=accuracy_score(true, pred), macro_f1=f1.mean(),
                             f1_low=f1[0], f1_mid=f1[1], f1_high=f1[2], adjacent_acc=1 - (cm[0, 2] + cm[2, 0]) / cm.sum())])
    seg.to_csv(os.path.join(QC, f"model_holdout_segments{tag}.csv"), index=False)
    log(f"segments: accuracy {seg.accuracy[0]:.3f} macro-F1 {seg.macro_f1[0]:.3f}; confusion rows=true [low, mid, high]: {cm.tolist()}")

    pt = pd.DataFrame({"listing_uid": dte.listing_uid, "y_log": yte, "pred_log": ens, "lo_log": lo - qhat, "hi_log": hi + qhat,
                       "price_vnd": np.exp(yte), "pred_vnd": np.exp(ens), "segment_true": true, "segment_pred": pred})
    # demo-condition predictions per row (pred_log_demo_address, _oldmethod, _nocoords), for breakdowns by group
    for vname, short in zip(variants, ["address", "oldmethod", "nocoords"]):
        pt[f"pred_log_demo_{short}"] = np.mean([var_preds[(vname, m, s)] for m in models for s in a.seeds], 0)
        pt[f"demo_level_{short}"] = np.asarray(variants[vname][2])
    pt.to_csv(os.path.join(QC, f"model_holdout_predictions{tag}.csv"), index=False)

    joblib.dump(dict(models=models, params=params, feature_cfg=cfg, seeds=a.seeds, alpha_secondary=alpha, qhat_cqr=qhat,
                     estimators={f"{k}_{m}_s{s}": est for (k, m, s), est in fitted.items()},
                     feature_columns={k: list(v[0].columns) for k, v in mats.items()},
                     note="estimators expect the feature matrix produced by src/model/run_improve.build_mats "
                          "(or src/model/extra.build_mats2 for round-2 configs) on dev+new rows; a stand-alone predictor API is future work"),
                os.path.join(PROC, f"model_final{tag}.joblib"), compress=3)
    with open(os.path.join(QC, "model_run_log.md"), "a") as fh:
        fh.write(f"\n## run_holdout{tag} {time.strftime('%Y-%m-%d %H:%M')} config={os.path.basename(fpath)}\n\n```\n{rt.round(4).to_string(index=False)}\n```\n")
    log("run_holdout done")


if __name__ == "__main__":
    main()
