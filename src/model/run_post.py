#!/usr/bin/env python
"""Stages 2-3 on the winning model of run_compare.py.

--parts  weights     B1  sample weights growing with |log price - median|  (alpha sweep)
         intervals   B2  quantile loss q=0.5; 80 % interval from q=0.1/0.9; conformal (CQR) calibration
         segments    A2  low / mid / high price segment from predicted price vs a direct classifier
         regions     B3  HCM-only model vs global; TE smoothing for provinces with few listings
         importance  C3  permutation importance by feature group on all outer folds
         drift       D1  example of the month-trend adjustment
All fits use the winner's global-best params and the standard feature set; GroupKFold(5) by house group.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.model.data import QC, group_folds, holdout, load  # noqa: E402
from src.model.evaluate import breakdown, coverage, metrics, price_deciles, province_group  # noqa: E402
from src.model.features import CATS, FeatureBuilder, base_table  # noqa: E402
from src.model.models import fit_predict  # noqa: E402
from src.model.run_compare import kind_of  # noqa: E402

LOGF = None
SEG_FIXED = (3e9, 10e9)
SEG_NAMES = ["thấp", "trung bình", "cao"]


def log(*s):
    msg = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in s)
    print(msg, flush=True)
    if LOGF:
        LOGF.write(msg + "\n")
        LOGF.flush()


def seg_labels(price, cuts):
    return np.digitize(price, cuts)  # 0 low, 1 mid, 2 high


def seg_metrics(true, pred, name, note=""):
    cm = confusion_matrix(true, pred, labels=[0, 1, 2])
    f1 = f1_score(true, pred, average=None, labels=[0, 1, 2])
    return dict(method=name, note=note, accuracy=accuracy_score(true, pred), macro_f1=f1.mean(),
                f1_low=f1[0], f1_mid=f1[1], f1_high=f1[2],
                adjacent_acc=1 - (cm[0, 2] + cm[2, 0]) / cm.sum(),
                share_true_low=(true == 0).mean(), share_true_mid=(true == 1).mean(), share_true_high=(true == 2).mean()), cm


def main():
    global LOGF
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="weights,intervals,segments,regions,importance,drift")
    ap.add_argument("--model", default=None, help="override the winner of run_compare")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n-jobs", type=int, default=5)
    ap.add_argument("--threads-per-fit", type=int, default=4)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    parts = set(a.parts.split(","))
    LOGF = open(os.path.join(QC, f"model_run_post{a.tag}.log"), "a")
    log("=" * 80)
    log("run_post start", vars(a))

    # ---- winner and params -----------------------------------------------------------------------
    res = pd.read_csv(os.path.join(QC, "model_compare_results.csv"))
    with open(os.path.join(QC, "model_compare_best_params.json")) as fh:
        bp = json.load(fh)
    gb = res[res.variant == "gbest"].groupby("model").medAPE.mean().sort_values()
    model = a.model or gb.index[0]
    params = bp[model]["global_best"]
    kind = kind_of(model)
    log(f"model {model} ({kind}) params {params}")
    try:
        oofp = pd.read_parquet(os.path.join(QC, "model_oof_predictions.parquet"))
    except Exception:
        oofp = pd.read_csv(os.path.join(QC, "model_oof_predictions.csv"))

    # ---- data ------------------------------------------------------------------------------------
    df = load()
    dev, _ = holdout(df)
    d = df.iloc[dev].reset_index(drop=True)
    assert (oofp.listing_uid.values == d.listing_uid.values).all(), "OOF file does not match dev rows"
    y = np.log(d.price_vnd.values.astype(float))
    price = d.price_vnd.values.astype(float)
    groups = d.house_group_id.values
    n, K = len(d), 5
    X, keys, native, txt = base_table(d)
    fb = FeatureBuilder(X, keys, native, y, groups, txt, native_cats=(kind == "native"))
    outer = {s: group_folds(groups, K, s) for s in a.seeds}
    o_tr = {(s, f): np.where(outer[s] != f)[0] for s in a.seeds for f in range(K)}
    o_va = {(s, f): np.where(outer[s] == f)[0] for s in a.seeds for f in range(K)}
    par = Parallel(n_jobs=a.n_jobs)
    thr = a.threads_per_fit
    base_pred = {s: oofp[f"{model}__gbest_s{s}"].values for s in a.seeds if f"{model}__gbest_s{s}" in oofp}
    dec = price_deciles(y)
    pgrp = province_group(d.province.values)

    def tasks_for(key, seed, fbuild=fb, alpha=None, quantile=None, mask=None, params_=None, mdl=model):
        tasks, meta = [], []
        for f in range(K):
            tr, va = o_tr[(seed, f)], o_va[(seed, f)]
            if mask is not None:
                tr, va = tr[mask[tr]], va[mask[va]]
            Xtr, Xva, ci, _ = fbuild.build(tr, va, seed)
            sw = 1 + alpha * np.abs(y[tr] - np.median(y[tr])) if alpha else None
            tasks.append(delayed(fit_predict)(mdl, params_ or params, Xtr, y[tr], Xva, ci, seed, thr, sw, quantile))
            meta.append((key, va))
        return tasks, meta

    def assemble(meta, preds):
        out = {}
        for (key, va), p in zip(meta, preds):
            out.setdefault(key, np.full(n, np.nan))[va] = p
        return out

    def tail_summary(pred, label):
        m = metrics(y, pred)
        bd = breakdown(y, pred, dec, "dec").set_index("group")
        return dict(label=label, medAPE=m["medAPE"], within20=m["within20"], R2=m["R2"], bias_all=m["bias_med_pct"],
                    medAPE_D1=bd.loc["D1", "medAPE"], bias_D1=bd.loc["D1", "bias_med_pct"],
                    medAPE_D10=bd.loc["D10", "medAPE"], bias_D10=bd.loc["D10", "bias_med_pct"],
                    tail_bias_abs=abs(bd.loc["D1", "bias_med_pct"]) + abs(bd.loc["D10", "bias_med_pct"]))

    # =============================================================================================
    if "weights" in parts:
        log("[B1] sample-weight sweep")
        tasks, meta = [], []
        for alpha in [0.5, 1.0, 2.0]:
            for s in a.seeds:
                t, m = tasks_for(("w", alpha, s), s, alpha=alpha)
                tasks += t
                meta += m
        out = assemble(meta, par(tasks))
        rows = []
        for s in a.seeds:
            if s in base_pred:
                rows.append(dict(tail_summary(base_pred[s], "alpha=0"), alpha=0.0, seed=s))
        for alpha in [0.5, 1.0, 2.0]:
            for s in a.seeds:
                rows.append(dict(tail_summary(out[("w", alpha, s)], f"alpha={alpha}"), alpha=alpha, seed=s))
                oofp[f"{model}__w{alpha}_s{s}"] = out[("w", alpha, s)]
        sw = pd.DataFrame(rows)
        sw.to_csv(os.path.join(QC, f"model_weights_sweep{a.tag}.csv"), index=False)
        agg = sw.groupby("alpha")[["medAPE", "within20", "bias_D1", "bias_D10", "tail_bias_abs"]].mean()
        log("  alpha sweep (mean over seeds):\n" + agg.round(4).to_string())

    # =============================================================================================
    if "intervals" in parts:
        log("[B2] quantile loss and 80 % prediction intervals")
        tasks, meta = [], []
        for s in a.seeds:
            for q in [0.5, 0.1, 0.9]:
                t, m = tasks_for(("q", q, s), s, quantile=q)
                tasks += t
                meta += m
        # CQR calibration: inner OOF quantile predictions inside each outer-train (seed 0 only)
        s0 = a.seeds[0]
        inner = {}
        for f in range(K):
            tr = o_tr[(s0, f)]
            fid = group_folds(groups[tr], K, 200 + f)
            for j in range(K):
                ta, tb = tr[fid != j], tr[fid == j]
                Xa, Xb, ci, _ = fb.build(ta, tb, s0)
                for q in [0.1, 0.9]:
                    tasks.append(delayed(fit_predict)(model, params, Xa, y[ta], Xb, ci, s0, thr, None, q))
                    meta.append((("cqr", f, q), tb))
                    inner[(f, j)] = tb
        out = assemble(meta, par(tasks))
        rows = []
        for s in a.seeds:
            m5 = metrics(y, out[("q", 0.5, s)])
            msq = metrics(y, base_pred[s]) if s in base_pred else {}
            rows.append(dict(item="point_q50", seed=s, medAPE=m5["medAPE"], MAPE=m5["MAPE"], within20=m5["within20"], R2=m5["R2"], bias=m5["bias_med_pct"]))
            if msq:
                rows.append(dict(item="point_squared", seed=s, medAPE=msq["medAPE"], MAPE=msq["MAPE"], within20=msq["within20"], R2=msq["R2"], bias=msq["bias_med_pct"]))
            lo, hi = out[("q", 0.1, s)], out[("q", 0.9, s)]
            cv = coverage(y, lo, hi)
            rows.append(dict(item="interval_raw_q10_q90", seed=s, **cv))
            oofp[f"{model}__q10_s{s}"], oofp[f"{model}__q90_s{s}"] = lo, hi
        # CQR on seed 0: per outer fold, calibrate on that fold's inner-OOF scores
        lo, hi = out[("q", 0.1, s0)], out[("q", 0.9, s0)]
        lo_c, hi_c = lo.copy(), hi.copy()
        qhat = {}
        for f in range(K):
            tr, va = o_tr[(s0, f)], o_va[(s0, f)]
            li, hi_ = out[("cqr", f, 0.1)][tr], out[("cqr", f, 0.9)][tr]
            score = np.maximum(li - y[tr], y[tr] - hi_)
            k = int(np.ceil((len(tr) + 1) * 0.8))
            qhat[f] = float(np.sort(score)[min(k, len(tr)) - 1])
            lo_c[va], hi_c[va] = lo[va] - qhat[f], hi[va] + qhat[f]
        cvc = coverage(y, lo_c, hi_c)
        rows.append(dict(item="interval_cqr", seed=s0, **cvc, qhat_mean=float(np.mean(list(qhat.values())))))
        oofp[f"{model}__q10cqr_s{s0}"], oofp[f"{model}__q90cqr_s{s0}"] = lo_c, hi_c
        # symmetric conformal on the point model: |residual| quantile from inner OOF of the point model is not
        # available here; use the raw-quantile interval centred on the point prediction instead (reported for reference)
        cov_rows = []
        for name, (l_, h_) in {"raw": (lo, hi), "cqr": (lo_c, hi_c)}.items():
            for lab, grp in [("decile", dec), ("province", pgrp)]:
                dfc = pd.DataFrame({"g": np.asarray(grp), "in": (y >= l_) & (y <= h_), "w": np.exp(h_ - l_) - 1})
                for g, sub in dfc.groupby("g", observed=True):
                    cov_rows.append(dict(interval=name, dimension=lab, group=str(g), n=len(sub), coverage=sub["in"].mean(), width_med_rel=sub.w.median()))
        pd.DataFrame(rows).to_csv(os.path.join(QC, f"model_intervals{a.tag}.csv"), index=False)
        pd.DataFrame(cov_rows).to_csv(os.path.join(QC, f"model_intervals_coverage{a.tag}.csv"), index=False)
        log("  " + pd.DataFrame(rows).round(4).to_string(index=False).replace("\n", "\n  "))

    # =============================================================================================
    if "segments" in parts:
        log("[A2] price segments")
        rows, cms = [], {}
        true_fixed = seg_labels(price, SEG_FIXED)
        for s in a.seeds:
            if s not in base_pred:
                continue
            m, cm = seg_metrics(true_fixed, seg_labels(np.exp(base_pred[s]), SEG_FIXED), "from_predicted_price", f"fixed 3/10 ty, seed {s}")
            rows.append(dict(m, seed=s, cuts="fixed"))
            cms[f"fixed_pred_s{s}"] = cm
        # direct classifier, fixed cuts
        tasks, meta = [], []
        for s in a.seeds:
            for f in range(K):
                tr, va = o_tr[(s, f)], o_va[(s, f)]
                Xtr, Xva, ci, _ = fb.build(tr, va, s)
                tasks.append(delayed(_clf_task)(Xtr, true_fixed[tr], Xva, ci, s, thr, kind))
                meta.append(((s,), va))
        out = assemble(meta, par(tasks))
        for s in a.seeds:
            m, cm = seg_metrics(true_fixed, out[(s,)].astype(int), "direct_classifier", f"fixed 3/10 ty, seed {s}")
            rows.append(dict(m, seed=s, cuts="fixed"))
            cms[f"fixed_clf_s{s}"] = cm
        # terciles computed on the train fold (reference to the progress report)
        s0 = a.seeds[0]
        if s0 in base_pred:
            tp = np.zeros(n, int)
            tt = np.zeros(n, int)
            for f in range(K):
                tr, va = o_tr[(s0, f)], o_va[(s0, f)]
                cuts = np.quantile(price[tr], [1 / 3, 2 / 3])
                tt[va] = seg_labels(price[va], cuts)
                tp[va] = seg_labels(np.exp(base_pred[s0][va]), cuts)
            m, cm = seg_metrics(tt, tp, "from_predicted_price", f"terciles in train fold, seed {s0}")
            rows.append(dict(m, seed=s0, cuts="terciles"))
            cms["terciles_pred_s0"] = cm
            # relative segment: predicted price/m2 vs district terciles of price/m2 (train fold)
            lppm2 = y - X["log_area"].values
            rel_t, rel_p = np.zeros(n, int), np.zeros(n, int)
            dkey = (d.province.astype(str) + "|" + d.district_old.astype(str)).values
            for f in range(K):
                tr, va = o_tr[(s0, f)], o_va[(s0, f)]
                qt = pd.DataFrame({"k": dkey[tr], "z": lppm2[tr]}).groupby("k").z.quantile([1 / 3, 2 / 3]).unstack()
                glob = np.quantile(lppm2[tr], [1 / 3, 2 / 3])
                for i in va:
                    c = qt.loc[dkey[i]].values if dkey[i] in qt.index else glob
                    rel_t[i] = np.digitize(lppm2[i], c)
                    rel_p[i] = np.digitize(base_pred[s0][i] - X["log_area"].values[i], c)
            m, cm = seg_metrics(rel_t, rel_p, "relative_to_district", f"price/m2 terciles within old district (train fold), seed {s0}")
            rows.append(dict(m, seed=s0, cuts="relative_district"))
            cms["relative_pred_s0"] = cm
        pd.DataFrame(rows).to_csv(os.path.join(QC, f"model_segments{a.tag}.csv"), index=False)
        cmrows = []
        for k, cm in cms.items():
            for i in range(3):
                cmrows.append(dict(setting=k, true=SEG_NAMES[i], **{f"pred_{SEG_NAMES[j]}": int(cm[i, j]) for j in range(3)}))
        pd.DataFrame(cmrows).to_csv(os.path.join(QC, f"model_segments_confusion{a.tag}.csv"), index=False)
        log("  " + pd.DataFrame(rows)[["method", "cuts", "seed", "accuracy", "macro_f1", "adjacent_acc"]].round(4).to_string(index=False).replace("\n", "\n  "))

    # =============================================================================================
    if "regions" in parts:
        log("[B3] HCM-only model and TE smoothing")
        rows = []
        hcm = (d.province.values == "Hồ Chí Minh")
        tasks, meta = [], []
        for s in a.seeds:
            t, m = tasks_for(("hcm", s), s, mask=hcm)
            tasks += t
            meta += m
        if kind == "te":
            for sm in [30.0, 100.0]:
                fbs_ = FeatureBuilder(X, keys, native, y, groups, txt, te_smooth=sm)
                for s in a.seeds:
                    t, m = tasks_for(("smooth", sm, s), s, fbuild=fbs_)
                    tasks += t
                    meta += m
        out = assemble(meta, par(tasks))
        for s in a.seeds:
            if s in base_pred:
                mg = metrics(y[hcm], base_pred[s][hcm])
                rows.append(dict(setting="global_model_on_HCM", seed=s, group="Hồ Chí Minh", n=int(hcm.sum()), **mg))
            mh = metrics(y[hcm], out[("hcm", s)][hcm])
            rows.append(dict(setting="HCM_only_model", seed=s, group="Hồ Chí Minh", n=int(hcm.sum()), **mh))
            if s in base_pred:
                for r in breakdown(y, base_pred[s], pgrp, "prov").itertuples():
                    rows.append(dict(setting="smooth=10 (default)", seed=s, group=r.group, n=r.n, medAPE=r.medAPE, within20=r.within20, bias_med_pct=r.bias_med_pct))
            if kind == "te":
                for sm in [30.0, 100.0]:
                    for r in breakdown(y, out[("smooth", sm, s)], pgrp, "prov").itertuples():
                        rows.append(dict(setting=f"smooth={sm:g}", seed=s, group=r.group, n=r.n, medAPE=r.medAPE, within20=r.within20, bias_med_pct=r.bias_med_pct))
        rg = pd.DataFrame(rows)
        rg.to_csv(os.path.join(QC, f"model_regions{a.tag}.csv"), index=False)
        log("  " + rg.groupby(["setting", "group"]).medAPE.mean().round(4).to_string().replace("\n", "\n  "))

    # =============================================================================================
    if "importance" in parts:
        log("[C3] permutation importance by feature group (all outer folds, seed 0)")
        s0 = a.seeds[0]
        fits = par(delayed(_fit_model_task)(model, params, *fb.build(o_tr[(s0, f)], o_va[(s0, f)], s0)[:3], y[o_tr[(s0, f)]], s0, thr)
                   for f in range(K))
        rows = []
        rng = np.random.RandomState(0)
        for f, (mdl, Xva, ci) in enumerate(fits):
            va = o_va[(s0, f)]
            cols = list(Xva.columns)
            grp = feature_groups(cols)
            base_rmse = np.sqrt(((predict_any(model, mdl, Xva, ci) - y[va]) ** 2).mean())
            for gname, gcols in grp.items():
                inc = []
                for _ in range(6):
                    Xp = Xva.copy()
                    perm = rng.permutation(len(Xp))
                    Xp[gcols] = Xva[gcols].values[perm]
                    inc.append(np.sqrt(((predict_any(model, mdl, Xp, ci) - y[va]) ** 2).mean()) - base_rmse)
                rows.append(dict(fold=f, group=gname, n_cols=len(gcols), rmse_increase=np.mean(inc), base_rmse=base_rmse))
        imp = pd.DataFrame(rows)
        imp.to_csv(os.path.join(QC, f"model_group_importance{a.tag}.csv"), index=False)
        log("  mean RMSE(log) increase when a group is shuffled:\n  " +
            imp.groupby("group").rmse_increase.agg(["mean", "std"]).sort_values("mean", ascending=False).round(4).to_string().replace("\n", "\n  "))

    # =============================================================================================
    if "drift" in parts:
        from src.model.drift import example_table
        ex = example_table()
        ex.to_csv(os.path.join(QC, f"model_drift_example{a.tag}.csv"), index=False)
        log("[D1] drift adjustment example (median house 5.85 ty):\n  " + ex.to_string(index=False).replace("\n", "\n  "))

    # ---- save extended OOF -----------------------------------------------------------------------
    new_cols = [c for c in oofp.columns if c.startswith(f"{model}__") and not c.split("__")[1].startswith(("gbest", "nested", "default"))]
    out_oof = oofp[["listing_uid", "y_log"] + new_cols]
    try:
        out_oof.to_parquet(os.path.join(QC, f"model_oof_post{a.tag}.parquet"), index=False)
    except Exception:
        out_oof.to_csv(os.path.join(QC, f"model_oof_post{a.tag}.csv"), index=False)
    with open(os.path.join(QC, "model_run_log.md"), "a") as fh:
        fh.write(f"\n## run_post {time.strftime('%Y-%m-%d %H:%M')} parts={sorted(parts)} model={model}\n\nsee model_run_post{a.tag}.log and model_*.csv\n")
    log("run_post done")


# ---- helpers used in workers ------------------------------------------------------------------------
def _clf_task(Xtr, ytr, Xva, cat_idx, seed, threads, kind):
    from threadpoolctl import threadpool_limits
    from src.model.models import _cat_strings
    with threadpool_limits(limits=threads):
        if kind == "native":
            from catboost import CatBoostClassifier
            m = CatBoostClassifier(iterations=600, depth=6, learning_rate=0.05, thread_count=threads, random_seed=seed,
                                   verbose=0, cat_features=cat_idx, allow_writing_files=False)
            Xtr, Xva = _cat_strings(Xtr, cat_idx), _cat_strings(Xva, cat_idx)
        else:
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
                                               categorical_features=cat_idx or None, early_stopping=False, random_state=seed)
        m.fit(Xtr, ytr)
        return np.asarray(m.predict(Xva)).ravel()


def _fit_model_task(model, params, Xtr, Xva, cat_idx, ytr, seed, threads):
    _, m = fit_predict(model, params, Xtr, ytr, Xva, cat_idx, seed=seed, threads=threads, return_model=True)
    return m, Xva, cat_idx


def predict_any(model, mdl, Xva, cat_idx):
    from src.model.models import _as_category, _cat_strings
    lib = model.split("_")[0]
    if lib == "xgb":
        Xva = _as_category(Xva, Xva, cat_idx)[1]
    elif lib == "cat":
        Xva = _cat_strings(Xva, cat_idx)
    return np.asarray(mdl.predict(Xva), float)


def feature_groups(cols):
    g = {
        "Vị trí chi tiết (TE quận/phường | district_old, ward)": [c for c in cols if c.startswith("te_") or c in ("district_old", "ward")],
        "Tỉnh + loại đơn vị": [c for c in cols if c in ("province", "ward_type")],
        "Diện tích & kích thước": [c for c in cols if c in ("log_area", "usable_area_m2", "width_m", "length_m", "ratio_usable_land") or c in ("usable_area_m2_na", "width_m_na", "length_m_na")],
        "Loại nhà": [c for c in cols if c == "property_type"],
        "Số tầng/phòng/WC": [c for c in cols if c.startswith(("num_floors", "num_bedrooms", "num_toilets"))],
        "Đường trước nhà": [c for c in cols if c.startswith("road_width")],
        "Pháp lý": [c for c in cols if c.startswith("legal")],
        "Hướng & nội thất": [c for c in cols if c in ("direction", "furnishing_status")],
        "Nguồn (source)": [c for c in cols if c == "source"],
        "Thu nhập cho thuê": [c for c in cols if c.startswith("rental_income")],
        "Cờ từ mô tả (txt_*)": [c for c in cols if c.startswith("txt_")],
        "Ô cấu trúc (has_*, hẻm xe hơi…)": [c for c in cols if c.startswith(("has_", "alley_", "shape_", "planning_", "no_completion", "dilapidated", "land_not", "other_condition"))],
    }
    return {k: v for k, v in g.items() if v}


if __name__ == "__main__":
    main()
