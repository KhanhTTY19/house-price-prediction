#!/usr/bin/env python
"""Diagnostics of the final pipeline S2 on the dev set (no test row is read or scored).

--mode fit (seed 0, the 5 grouped folds of run_ablation / run_tune), the only fits of the diagnostics:
  refit     the chosen parameters on each full train fold (the tuning runs keep no models)
  perm      permutation importance by feature group on these models (the group's columns shuffled together,
            3 repeats, change of the fold medAPE on the validation fold)
  (the train / validation gap comes from the tuning runs)
--mode analyze (no fits): error breakdowns of the final CV out-of-fold predictions and the external-overlap check
            (listings whose street / price / area match an external listing) along steps B, C (S4) and D (S2).
    python src/model/run_diag_s2.py --mode fit --chosen CHOSEN.json --out DIR
    python src/model/run_diag_s2.py --mode analyze --chosen CHOSEN.json --candidates CAND.json --tune-runs SCREEN VERIFY \
        --steps-run STEPS_DIR --ablation-run ABL_DIR --out DIR
analyze reads nothing unchecked: the tuning runs through run_tune.read_run / choice_table (and the chosen file must be
the rule's result on them), steps / ablation runs through ablation_report.check_run, the same fold map and stage-4
parameters for B, C (S4), D (S2), and an external-overlap map that covers every dev listing.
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
from src.model.data import QC, group_folds  # noqa: E402
from src.model.evaluate import breakdown, metrics, price_deciles, province_group  # noqa: E402
from src.model.extra import COORD_COLS, build_mats  # noqa: E402
from src.model.models_boosting import _cat_strings, fit as boost_fit  # noqa: E402
from src.model.run_ablation import K, check_schema, md5  # noqa: E402
from src.model.ablation_report import check_run  # noqa: E402
from src.model.run_tune import KEEP_OLD_WITHIN, OLD, choice_table, dev_pack, inputs, params_of  # noqa: E402

REPEATS = 3


def feature_groups(cols):
    g = {}
    for c in cols:
        if c.startswith("te_"):
            g[c] = "target_encoding"
        elif c.startswith("txt_svd"):
            g[c] = "text_svd"
        elif c.startswith("txt_"):
            g[c] = "regex_flags"
        elif c in COORD_COLS:
            g[c] = "coordinates"
        elif c.startswith("ext_model"):
            g[c] = "transfer_model"
        elif c.startswith("ext_"):
            g[c] = "external_prior"
        else:
            g[c] = "structured"
    return g


def fit_one(prm, m, seed, threads, perm=False, y_va=None):
    """Fit CatBoost-TE (the pipeline's own call); validation / train predictions; optional group permutation."""
    from threadpoolctl import threadpool_limits
    Xtr, Xva, ci, ytr = m[0], m[1], m[2], m[3]
    t0 = time.time()
    with threadpool_limits(limits=threads):
        cb, Xva_c = boost_fit("cat", prm, Xtr, ytr, Xva, ci, seed, threads)
        sec = time.time() - t0
        pva = np.asarray(cb.predict(Xva_c), float)
        ptr = np.asarray(cb.predict(_cat_strings(Xtr, ci)), float)
        imp = []
        if perm:
            base = metrics(y_va, pva)["medAPE"]
            groups = feature_groups(list(Xva_c.columns))
            for grp in sorted(set(groups.values())):
                cols = [c for c in Xva_c.columns if groups[c] == grp]
                for r in range(REPEATS):
                    rng = np.random.RandomState(1000 + r)
                    Xp, order = Xva_c.copy(), rng.permutation(len(Xva_c))
                    for c in cols:  # one shared row order; column by column keeps each dtype (integer categoricals)
                        Xp[c] = Xva_c[c].values[order]
                    imp.append(dict(group=grp, n_cols=len(cols), repeat=r,
                                    d_medAPE=metrics(y_va, np.asarray(cb.predict(Xp), float))["medAPE"] - base))
    return pva, ptr, sec, imp


def mode_fit(a):
    os.makedirs(a.out, exist_ok=False)
    logf = open(os.path.join(a.out, "diag.log"), "a")

    def log(*msg):
        s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in msg)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    chosen, _, m1, m2 = validated_chosen(a)
    prm = chosen["params"]
    d, y, groups, pack, cfg, folder, txt, _ = dev_pack("S2")
    n = len(d)
    seed = 0
    manifest = dict(chosen=chosen["setting"], params=prm, tune_runs=[m1["run_id"], m2["run_id"]],
                    inputs=inputs(cfg, folder, [seed]),
                    repeats=REPEATS, status="running")
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1, default=str)
    log("run_diag_s2 fit", vars(a), prm)
    fid = group_folds(groups, K, seed)
    par = Parallel(n_jobs=a.n_jobs)

    # ---- refit on each full train fold + permutation importance on its validation fold --------------------------
    jobs = [(f, np.where(fid != f)[0], np.where(fid == f)[0]) for f in range(K)]
    mats = par(delayed(build_mats)(pack, cfg, t, v, seed) for _, t, v in jobs)
    check_schema(cfg, mats, txt)
    res = par(delayed(fit_one)(prm, m, seed, a.threads_per_fit, perm=True, y_va=y[v]) for (f, t, v), m in zip(jobs, mats))
    rows, imps = [], []
    oof = np.full(n, np.nan)
    for (f, t, v), (pva, ptr, sec, imp) in zip(jobs, res):
        mv, mt = metrics(y[v], pva), metrics(y[t], ptr)
        rows.append(dict(fold=f, n_train=len(t), medAPE=mv["medAPE"], within20=mv["within20"], R2=mv["R2"],
                         train_medAPE=mt["medAPE"], train_R2=mt["R2"], fit_sec=sec))
        imps += [dict(fold=f, **x) for x in imp]
        oof[v] = pva
    refit = pd.DataFrame(rows)
    refit.to_csv(os.path.join(a.out, "refit_folds.csv"), index=False)
    log("refit on the full train folds:\n" + refit.round(4).to_string(index=False))
    imp = pd.DataFrame(imps)
    imp.to_csv(os.path.join(a.out, "perm_importance_folds.csv"), index=False)
    ims = imp.groupby(["group", "n_cols"]).d_medAPE.agg(["mean", "std", "min", "max"]).reset_index().sort_values("mean", ascending=False)
    ims.to_csv(os.path.join(a.out, "perm_importance.csv"), index=False)
    log("permutation importance by group (medAPE increase, points x100 = %):\n" + (ims.assign(**{c: ims[c] * 100 for c in ("mean", "std", "min", "max")})).round(3).to_string(index=False))
    pd.DataFrame({"listing_uid": d.listing_uid.values, "fold": fid, "pred_log": oof}).to_csv(
        os.path.join(a.out, "oof_full_refit_seed0.csv.gz"), index=False)

    changed = inputs(cfg, folder, [seed]) != manifest["inputs"]
    manifest["status"] = "invalid: inputs changed during the run" if changed else "complete"
    manifest["outputs_md5"] = {f: md5(os.path.join(a.out, f)) for f in (
        "refit_folds.csv", "perm_importance_folds.csv", "perm_importance.csv", "oof_full_refit_seed0.csv.gz")}
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1, default=str)
    if changed:
        raise RuntimeError("code, data or lookup tables changed during the diagnostics run; outputs are not usable")
    log("run_diag_s2 fit done", manifest["status"])


def overlap_flags(dev_uid, path):
    """True / False external-overlap flag for every dev listing; a listing missing from the map is an error, not a
    'not matched' (the map is a post-fit diagnostic detector, not a feature)."""
    ovt = pd.read_csv(path)
    if ovt.listing_uid.duplicated().any():
        raise ValueError(f"{path}: duplicated listing_uid")
    ov = ovt.set_index("listing_uid").ext_match.reindex(dev_uid)
    if ov.isna().any():
        raise ValueError(f"{path}: no overlap flag for {int(ov.isna().sum())} dev listings")
    if not set(ov.astype(str).str.lower().unique()) <= {"true", "false"}:
        raise ValueError(f"{path}: overlap flags other than True / False")
    return ov.astype(str).str.lower().eq("true").values


def validated_chosen(a):
    """The chosen file must be the pre-declared rule applied to the validated screening / verification runs."""
    if not (a.tune_runs and a.candidates):
        raise ValueError("--tune-runs SCREEN VERIFY and --candidates are required")
    chosen = json.load(open(a.chosen))
    t, m1, m2 = choice_table(a.tune_runs[0], a.tune_runs[1], a.candidates)  # validates both runs and the candidates
    best, old = t.iloc[0], t[(t.setting == OLD[0]) & (t.iterations == OLD[1])].iloc[0]
    st, it = (OLD if old.medAPE_mean - best.medAPE_mean <= KEEP_OLD_WITHIN else (best.setting, int(best.iterations)))
    if (chosen["setting"], chosen["iterations"], chosen["params"], chosen["runs"]) != (st, it, params_of(st), [m1["run_id"], m2["run_id"]]):
        raise ValueError("the chosen file does not match the rule applied to these tuning runs")
    return chosen, (st, it), m1, m2


def stage4_params(m, name):
    c = m["configs"][name]
    return c.get("params", m["inputs"].get("params"))  # runs of the earlier runner keep one parameter set in inputs


def mode_analyze(a):
    """No fits. Final CV (chosen point, 3 seeds) error breakdowns; external overlap along steps B, C, D."""
    os.makedirs(a.out, exist_ok=False)
    chosen, (st, it), m1, m2 = validated_chosen(a)
    o = pd.concat([pd.read_csv(os.path.join(r, "oof", f"{st}_it{it}.csv.gz")) for r in a.tune_runs])
    d, y, groups, pack, cfg, folder, txt, _ = dev_pack("S2")
    dev_uid = pd.Index(d.listing_uid.values)
    if set(o.listing_uid) != set(dev_uid) or sorted(set(o.seed)) != [0, 1, 2] or o.duplicated(["listing_uid", "seed"]).any():
        raise ValueError("final CV out-of-fold predictions do not cover the current dev rows once per seed")
    yv = pd.Series(y, index=dev_uid)
    out = []
    for s, g in o.groupby("seed"):
        mm = metrics(yv.reindex(g.listing_uid).values, g.pred_log.values)
        out.append(dict(seed=s, **mm))
    per_seed = pd.DataFrame(out)
    if not np.isfinite(per_seed.drop(columns="seed").values).all():
        raise ValueError("non-finite final CV metrics")
    per_seed.to_csv(os.path.join(a.out, "final_cv_per_seed.csv"), index=False)
    avg = o.groupby("listing_uid").pred_log.mean().reindex(dev_uid).values  # 3-seed average per listing
    match = overlap_flags(dev_uid, os.path.join(QC, "ext_overlap_rows.csv"))
    geo_level = pack.geo["old"].geo_level.values if isinstance(pack.geo, dict) else pack.geo.geo_level.values
    segment = np.array(["<3 ty", "3-10 ty", ">10 ty"])[np.digitize(np.exp(y), (3e9, 10e9))]  # actual asking price
    parts = [breakdown(y, avg, price_deciles(y), "price_decile"),
             breakdown(y, avg, segment, "price_segment"),
             breakdown(y, avg, province_group(d.province.values), "province_group"),
             breakdown(y, avg, d.province.values, "province"),
             breakdown(y, avg, d.property_type.values, "property_type"),
             breakdown(y, avg, d.source.values, "source"),
             breakdown(y, avg, np.where(geo_level <= 1, "street", np.where(geo_level == 2, "ward", "district_or_worse")),
                       "coordinate_level"),
             breakdown(y, avg, np.where(match, "matched", "not_matched"), "external_overlap")]
    bd = pd.concat(parts, ignore_index=True)
    bd.to_csv(os.path.join(a.out, "error_breakdown.csv"), index=False)

    # external overlap along the steps (stage-4 parameters, 3 seeds each): B (no external data), C = S4, D = S2
    ms, _, _ = check_run(a.steps_run, ["B"])
    ma, _, _ = check_run(a.ablation_run, ["S4", "S2"])
    if md5(os.path.join(a.steps_run, "fold_map.csv")) != md5(os.path.join(a.ablation_run, "fold_map.csv")):
        raise ValueError("steps run and ablation run use different fold maps")
    if ms["inputs"]["seeds"] != ma["inputs"]["seeds"] or stage4_params(ms, "B") != stage4_params(ma, "S2"):
        raise ValueError("steps run and ablation run differ in seeds or stage-4 parameters")
    for k in ("housing_merged_md5", "split_md5", "geo"):
        if ms["inputs"][k] != ma["inputs"][k]:
            raise ValueError(f"steps run and ablation run differ in {k}")
    fm = pd.read_csv(os.path.join(a.steps_run, "fold_map.csv"))
    if set(fm.listing_uid) != set(dev_uid):
        raise ValueError("the steps / ablation fold map does not cover the current dev rows")
    rows = []
    for step, run, name in (("B", a.steps_run, "B"), ("C", a.ablation_run, "S4"), ("D", a.ablation_run, "S2")):
        oo = pd.read_csv(os.path.join(run, "oof", f"{name}.csv.gz"))  # checked by check_run (hash, coverage, folds)
        for s, g in oo.groupby("seed"):
            p = g.set_index("listing_uid").pred_log.reindex(dev_uid).values
            for sub, mask in (("matched", match), ("not_matched", ~match), ("all", np.ones(len(match), bool))):
                rows.append(dict(step=step, config=name, seed=s, subset=sub, n=int(mask.sum()), **metrics(y[mask], p[mask])))
    eo = pd.DataFrame(rows)
    eos = eo.groupby(["step", "config", "subset", "n"]).agg(medAPE=("medAPE", "mean"), within20=("within20", "mean")).reset_index()
    eos.to_csv(os.path.join(a.out, "external_overlap_by_step.csv"), index=False)
    json.dump(dict(chosen=chosen, tune_runs=[m1["run_id"], m2["run_id"]], steps_run=[a.steps_run, ms["run_id"]],
                   ablation_run=[a.ablation_run, ma["run_id"]], n_rows=len(d), n_matched=int(match.sum()),
                   overlap_map_md5=md5(os.path.join(QC, "ext_overlap_rows.csv")),
                   outputs_md5={f: md5(os.path.join(a.out, f)) for f in ("final_cv_per_seed.csv", "error_breakdown.csv",
                                                                        "external_overlap_by_step.csv")}),
              open(os.path.join(a.out, "manifest.json"), "w"), indent=1, default=str)
    pd.set_option("display.width", 220)
    print(per_seed[["seed", "medAPE", "within10", "within20", "MAE_trieu", "MAPE", "R2"]].round(4).to_string(index=False))
    print(bd.round(4).to_string(index=False))
    print(eos.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["fit", "analyze"])
    ap.add_argument("--chosen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tune-runs", nargs=2, default=None)
    ap.add_argument("--candidates", default=None)
    ap.add_argument("--steps-run", default=None)
    ap.add_argument("--ablation-run", default=None)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--threads-per-fit", type=int, default=5)
    a = ap.parse_args()
    (mode_fit if a.mode == "fit" else mode_analyze)(a)


if __name__ == "__main__":
    main()
