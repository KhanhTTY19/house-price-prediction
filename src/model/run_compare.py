#!/usr/bin/env python
"""Stage 1 - model comparison with nested GroupKFold tuning.

For every model: random search (n_iter configs) scored by an inner GroupKFold inside each outer train fold
(seed 0) -> per-fold best config -> honest "nested" out-of-fold predictions. The config with the best mean inner
score across all outer folds ("global best") is then re-run on seeds 0, 1, 2 so the comparison table has a
spread. On the winner we add feature variants (A3 txt selection on train, C1 location-encoding levels) and two
sanity checks (label permutation, random row split vs group split).

Outputs (data/processed/qc/): model_compare_results.csv, model_compare_best_params.json,
model_compare_inner_scores.csv, model_compare_errors.csv, model_oof_predictions.parquet, model_run_compare.log.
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
from src.model.data import QC, group_folds, holdout, load, split_balance  # noqa: E402
from src.model.evaluate import error_breakdown, metrics  # noqa: E402
from src.model.features import FeatureBuilder, base_table  # noqa: E402
from src.model.models import DEFAULTS, available, fit_predict, sample_configs  # noqa: E402

LOGF = None


def log(*s):
    msg = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in s)
    print(msg, flush=True)
    if LOGF:
        LOGF.write(msg + "\n")
        LOGF.flush()


def _fit_task(model, params, Xtr, ytr, Xap, cat_idx, seed, threads, sw=None):
    return fit_predict(model, params, Xtr, ytr, Xap, cat_idx, seed=seed, threads=threads, sample_weight=sw)


def kind_of(model):
    return "native" if model == "cat" else "te"


def main():
    global LOGF
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--n-iter", type=int, default=12)
    ap.add_argument("--inner", type=int, default=3)
    ap.add_argument("--outer", type=int, default=5)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n-jobs", type=int, default=5)
    ap.add_argument("--threads-per-fit", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="smoke test: hgb only, tiny search, one seed")
    ap.add_argument("--skip-variants", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.quick:
        a.models, a.n_iter, a.inner, a.seeds = a.models or ["base", "hgb"], 2, 2, [0]
    os.makedirs(QC, exist_ok=True)
    LOGF = open(os.path.join(QC, f"model_run_compare{a.tag}.log"), "a")
    log("=" * 80)
    log("run_compare start", vars(a))

    # ---- data ------------------------------------------------------------------------------------
    df = load()
    dev, test = holdout(df)
    log(f"rows {len(df)} | dev {len(dev)} | test {len(test)} (held out, untouched here)")
    bal = split_balance(df, dev, test)
    bal.to_csv(os.path.join(QC, "model_split_balance.csv"), index=False)
    worst = (bal.dev_pct - bal.test_pct).abs().max()
    log(f"holdout balance: max |dev-test| share difference = {worst:.1f} pts")
    d = df.iloc[dev].reset_index(drop=True)
    y = np.log(d.price_vnd.values.astype(float))
    groups = d.house_group_id.values
    X, keys, native, txt = base_table(d)
    fbs = {"te": FeatureBuilder(X, keys, native, y, groups, txt, native_cats=False),
           "native": FeatureBuilder(X, keys, native, y, groups, txt, native_cats=True)}
    n = len(d)

    models = a.models or available()
    avail = available()
    models = [m for m in models if m in avail or m == "base"]
    log("models:", models, "| available libs:", avail)

    # ---- folds (outer per seed, inner inside each outer train of seed 0) ---------------------------
    outer = {s: group_folds(groups, a.outer, s) for s in a.seeds}
    o_tr = {(s, f): np.where(outer[s] != f)[0] for s in a.seeds for f in range(a.outer)}
    o_va = {(s, f): np.where(outer[s] == f)[0] for s in a.seeds for f in range(a.outer)}
    s0 = a.seeds[0]
    i_tr, i_va = {}, {}
    for f in range(a.outer):
        tr = o_tr[(s0, f)]
        fid = group_folds(groups[tr], a.inner, 100 + f)
        for j in range(a.inner):
            i_tr[(f, j)], i_va[(f, j)] = tr[fid != j], tr[fid == j]

    cache = {}

    def build(kind, key, tr, va, seed=0):
        if (kind, key) not in cache:
            cache[(kind, key)] = fbs[kind].build(tr, va, seed)
        return cache[(kind, key)]

    par = Parallel(n_jobs=a.n_jobs, verbose=0)
    rows, oof, best_params, inner_rows = [], {}, {}, []

    def record(model, variant, seed, params, pred, note=""):
        m = metrics(y, pred)
        m.update(model=model, variant=variant, seed=seed, params=json.dumps(params, default=str), note=note)
        rows.append(m)
        oof[f"{model}__{variant}_s{seed}"] = pred
        log(f"  {model:8s} {variant:12s} seed {seed}: medAPE {m['medAPE']*100:.2f}% | ±20% {m['within20']*100:.1f}% | R² {m['R2']:.4f} | bias {m['bias_med_pct']:+.2f}%")
        pd.DataFrame(rows).to_csv(os.path.join(QC, f"model_compare_results{a.tag}.csv"), index=False)

    # ---- baseline: median log(price/m2) of old district (shrunk) + log area ------------------------
    if "base" in models:
        log("[base] district median price/m2 x area")
        for s in a.seeds:
            pred = np.zeros(n)
            for f in range(a.outer):
                tr, va = o_tr[(s, f)], o_va[(s, f)]
                t = fbs["te"].te_fit(tr)
                pred[va] = fbs["te"].te_apply(t, va)["te_district"].values + X["log_area"].values[va]
            record("base", "fixed", s, {}, pred)

    # ---- learned models --------------------------------------------------------------------------
    for model in [m for m in models if m != "base"]:
        kind = kind_of(model)
        cfgs = sample_configs(model, a.n_iter, seed=0)
        log(f"[{model}] tuning {len(cfgs)} configs x {a.outer} outer x {a.inner} inner folds")
        t0 = time.time()
        tasks, meta = [], []
        for f in range(a.outer):
            for j in range(a.inner):
                Xtr, Xva, cat_idx, _ = build(kind, ("inner", f, j), i_tr[(f, j)], i_va[(f, j)])
                for i, cfg in enumerate(cfgs):
                    tasks.append(delayed(_fit_task)(model, cfg, Xtr, y[i_tr[(f, j)]], Xva, cat_idx, 0, a.threads_per_fit))
                    meta.append((f, j, i))
        preds = par(tasks)
        score = np.full((a.outer, len(cfgs), a.inner), np.nan)
        for (f, j, i), p in zip(meta, preds):
            score[f, i, j] = metrics(y[i_va[(f, j)]], p)["medAPE"]
        per_fold_best = score.mean(2).argmin(1)
        gmean = score.mean((0, 2))
        gbest = int(gmean.argmin())
        for i, cfg in enumerate(cfgs):
            inner_rows.append(dict(model=model, cfg=i, params=json.dumps(cfg, default=str), inner_medAPE_mean=gmean[i],
                                   inner_medAPE_sd=score[:, i, :].std(), chosen_in_folds=int((per_fold_best == i).sum())))
        pd.DataFrame(inner_rows).to_csv(os.path.join(QC, f"model_compare_inner_scores{a.tag}.csv"), index=False)
        log(f"  inner search done in {time.time()-t0:.0f}s; global best cfg {gbest}: {cfgs[gbest]} (inner medAPE {gmean[gbest]*100:.2f}%)")
        log(f"  per-fold best cfgs: {per_fold_best.tolist()}; default-params reference inner score not run")
        best_params[model] = dict(global_best=cfgs[gbest], per_fold_best=[cfgs[i] for i in per_fold_best],
                                  inner_medAPE_global_best=float(gmean[gbest]))
        with open(os.path.join(QC, f"model_compare_best_params{a.tag}.json"), "w") as fh:
            json.dump(best_params, fh, indent=1, default=str, ensure_ascii=False)

        # nested OOF (seed 0, per-fold best)
        tasks = []
        for f in range(a.outer):
            tr, va = o_tr[(s0, f)], o_va[(s0, f)]
            Xtr, Xva, cat_idx, _ = build(kind, ("outer", s0, f), tr, va, s0)
            tasks.append(delayed(_fit_task)(model, cfgs[per_fold_best[f]], Xtr, y[tr], Xva, cat_idx, s0, a.threads_per_fit))
        pred = np.zeros(n)
        for f, p in enumerate(par(tasks)):
            pred[o_va[(s0, f)]] = p
        record(model, "nested", s0, {"per_fold": per_fold_best.tolist()}, pred)

        # global best on every seed; default params on seed 0 as "no tuning" reference
        for variant, params, seeds in [("gbest", cfgs[gbest], a.seeds), ("default", DEFAULTS.get(model, {}), [s0])]:
            for s in seeds:
                tasks = []
                for f in range(a.outer):
                    tr, va = o_tr[(s, f)], o_va[(s, f)]
                    Xtr, Xva, cat_idx, _ = build(kind, ("outer", s, f), tr, va, s)
                    tasks.append(delayed(_fit_task)(model, params, Xtr, y[tr], Xva, cat_idx, s, a.threads_per_fit))
                pred = np.zeros(n)
                for f, p in enumerate(par(tasks)):
                    pred[o_va[(s, f)]] = p
                record(model, variant, s, params, pred)
        log(f"  [{model}] total {time.time()-t0:.0f}s")

    # ---- winner ----------------------------------------------------------------------------------
    res = pd.DataFrame(rows)
    gb = res[res.variant == "gbest"].groupby("model").medAPE.mean().sort_values()
    if gb.empty:
        log("no learned model ran; stop")
        return
    winner = gb.index[0]
    log(f"winner by mean medAPE over seeds (gbest): {winner} = {gb.iloc[0]*100:.2f}%  | ranking: " +
        ", ".join(f"{k} {v*100:.2f}%" for k, v in gb.items()))
    wparams = best_params[winner]["global_best"]
    wkind = kind_of(winner)

    # error breakdown of the winner (gbest, seed 0)
    pw = oof[f"{winner}__gbest_s{s0}"]
    eb = error_breakdown(d, y, pw)
    eb.insert(0, "model", winner)
    eb.to_csv(os.path.join(QC, f"model_compare_errors{a.tag}.csv"), index=False)
    log("  winner bias by price decile (D1 lowest .. D10 highest): " +
        " ".join(f"{r.group}:{r.bias_med_pct:+.0f}%" for r in eb[eb.dimension == "price_decile"].itertuples()))

    def run_variant(name, fb, params, model, seeds):
        for s in seeds:
            tasks = []
            for f in range(a.outer):
                tr, va = o_tr[(s, f)], o_va[(s, f)]
                Xtr, Xva, cat_idx, info = fb.build(tr, va, s)
                tasks.append(delayed(_fit_task)(model, params, Xtr, y[tr], Xva, cat_idx, s, a.threads_per_fit))
            pred = np.zeros(n)
            for f, p in enumerate(par(tasks)):
                pred[o_va[(s, f)]] = p
            record(model, name, s, params, pred, note=f"n_features={info['n_features']} txt_kept={len(info['txt_kept'])}")

    if not a.skip_variants:
        # A3: choose txt flags on the train part only
        log(f"[variants on {winner}] A3 txt selection on train")
        run_variant("A3_txt_train", FeatureBuilder(X, keys, native, y, groups, txt, native_cats=(wkind == "native"),
                                                   txt_select="train"), wparams, winner, a.seeds)
        # C1: location-encoding levels (only meaningful for the TE kind)
        te_model = winner if wkind == "te" else (gb.drop(index=[m for m in gb.index if kind_of(m) == "native"]).index[0]
                                                 if any(kind_of(m) == "te" for m in gb.index) else None)
        if te_model:
            tparams = best_params[te_model]["global_best"]
            for name, levels in [("C1a_ward_type", ["province", "district", "ward", "ward_type"]),
                                 ("C1b_no_ward", ["province", "district"]),
                                 ("C1c_district_type", ["province", "district", "district_type", "ward"])]:
                log(f"[variants on {te_model}] {name} levels={levels}")
                run_variant(name, FeatureBuilder(X, keys, native, y, groups, txt, te_levels=levels), tparams, te_model, a.seeds)

    # ---- sanity checks on the winner -------------------------------------------------------------
    log(f"[sanity on {winner}] label permutation and random-row split")
    rng = np.random.RandomState(0)
    yp = y[rng.permutation(n)]
    fbp = FeatureBuilder(X, keys, native, yp, groups, txt, native_cats=(wkind == "native"))
    tasks = []
    for f in range(a.outer):
        tr, va = o_tr[(s0, f)], o_va[(s0, f)]
        Xtr, Xva, cat_idx, _ = fbp.build(tr, va, s0)
        tasks.append(delayed(_fit_task)(winner, wparams, Xtr, yp[tr], Xva, cat_idx, s0, a.threads_per_fit))
    pred = np.zeros(n)
    for f, p in enumerate(par(tasks)):
        pred[o_va[(s0, f)]] = p
    mperm = metrics(yp, pred)
    log(f"  permuted labels: R² {mperm['R2']:.4f} (expect ~0), medAPE {mperm['medAPE']*100:.1f}%")
    rows.append(dict(mperm, model=winner, variant="sanity_permuted", seed=s0, params=json.dumps(wparams), note="labels shuffled"))

    rid = rng.permutation(n) % a.outer  # random rows, ignores house groups
    tasks = []
    for f in range(a.outer):
        tr, va = np.where(rid != f)[0], np.where(rid == f)[0]
        Xtr, Xva, cat_idx, _ = fbs[wkind].build(tr, va, s0)
        tasks.append(delayed(_fit_task)(winner, wparams, Xtr, y[tr], Xva, cat_idx, s0, a.threads_per_fit))
    pred = np.zeros(n)
    for f, p in enumerate(par(tasks)):
        pred[rid == f] = p
    mrand = metrics(y, pred)
    mgrp = metrics(y, pw)
    log(f"  random-row split medAPE {mrand['medAPE']*100:.2f}% vs group split {mgrp['medAPE']*100:.2f}% "
        f"(gap {100*(mgrp['medAPE']-mrand['medAPE']):+.2f} pts; > 1 pt would mean leakage through re-posts)")
    rows.append(dict(mrand, model=winner, variant="sanity_randomsplit", seed=s0, params=json.dumps(wparams), note="rows split ignoring groups"))

    # ---- save ------------------------------------------------------------------------------------
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(QC, f"model_compare_results{a.tag}.csv"), index=False)
    oofdf = pd.DataFrame({"listing_uid": d.listing_uid.values, "y_log": y, **oof})
    try:
        oofdf.to_parquet(os.path.join(QC, f"model_oof_predictions{a.tag}.parquet"), index=False)
    except Exception as e:  # pyarrow missing
        log("parquet failed, writing csv:", e)
        oofdf.to_csv(os.path.join(QC, f"model_oof_predictions{a.tag}.csv"), index=False)
    summ = res[res.variant.isin(["fixed", "gbest", "nested", "default"])].groupby(["model", "variant"]).agg(
        medAPE=("medAPE", "mean"), medAPE_sd=("medAPE", "std"), within20=("within20", "mean"), R2=("R2", "mean"),
        bias=("bias_med_pct", "mean"), n_seeds=("seed", "count")).reset_index().sort_values("medAPE")
    log("summary:\n" + summ.to_string(index=False))
    with open(os.path.join(QC, "model_run_log.md"), "a") as fh:
        fh.write(f"\n## run_compare {time.strftime('%Y-%m-%d %H:%M')} {a.tag}\n\n")
        fh.write(f"args: `{vars(a)}`\n\nwinner: **{winner}** medAPE {gb.iloc[0]*100:.2f}% (mean of seeds {a.seeds})\n\n")
        try:
            fh.write(summ.to_markdown(index=False, floatfmt=".4f") + "\n")
        except ImportError:  # tabulate not installed
            fh.write("```\n" + summ.to_string(index=False) + "\n```\n")
    log("run_compare done")


if __name__ == "__main__":
    main()
