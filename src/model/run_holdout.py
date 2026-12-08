#!/usr/bin/env python
"""Final training of S2 and the one and only evaluation on the held-out test set (15 % of house groups).

The configuration is config/s2.json: the S2 features (111 columns) and CatBoost-TE with the chosen parameters (T0),
5 seeds. Every model is fitted on ALL dev rows (target encoding out-of-fold for the dev rows, as in the CV; TF-IDF /
SVD fitted on the dev rows; external tables are a row-wise join). The test prediction is the mean of the 5 seeds on
the log scale. Reported once: metrics, error breakdowns (price decile, segment, province group, province, source,
property type, coordinate level), price segments (< 3 / 3-10 / > 10 billion VND) from the predicted price.
Subgroups with an external match / a dev twin: src/model_check/ext_overlap.py and leak_twins.py on the predictions.

    python src/model/run_holdout.py [--out data/processed/qc/s2/final_test]
The output directory must not exist (the test set is scored once). Outputs: manifest.json, test_metrics.csv,
test_breakdown.csv, test_segments.csv, test_predictions.csv, and data/processed/model_final_s2.joblib: ONE file with the
5 fitted models and the serving state of the same fit (make_serving: the target-encoding tables fitted on all dev rows,
the fitted TF-IDF vectoriser + SVD, category lists, column names / dtypes / categorical indices, coordinate centres,
the external key tables, the SHA-256 of every lookup file the predictor reads). predictor.py only loads and applies it.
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
from src.model.data import PROC, QC, holdout, load  # noqa: E402
from src.model.evaluate import breakdown, metrics, price_deciles, province_group  # noqa: E402
from src.model.extra import (PROC as _PROC, SERVING_PRIOR, Pack, build_mats, load_ext, load_geo_sources,  # noqa: E402
                             serving_lookups)
from src.model.features import CATS, base_table  # noqa: E402
from src.model.models import fit_predict  # noqa: E402
from src.model.run_ablation import CONFIG, EXT_DIR, check_schema, code_hash, md5, read_config  # noqa: E402
from src.model.text_model import prepare  # noqa: E402

MODEL_FILE = os.path.join(PROC, "model_final_s2.joblib")
SEG = (3e9, 10e9)
SEG_NAMES = ["<3 ty", "3-10 ty", ">10 ty"]


def final_matrices(df, fit_idx, apply_idx, cfg):
    """The S2 matrices of the final model: fitted on fit_idx (all dev rows), applied to apply_idx (the test rows).
    Returns Xfit, Xapp, cat_idx, y_fit, pack (rows of df), state (the fitted objects that produced Xapp: inference
    target-encoding tables and the TF-IDF vectoriser + SVD; build_mats(keep_state=True))."""
    y = np.log(df.price_vnd.values.astype(float))
    X, keys, txt = base_table(df)
    pack = Pack(X, keys, y, df.split_group.values, txt, prepare(df),
                ext=load_ext(df, EXT_DIR, transfer=(cfg["ext"] == "all_model")) if cfg.get("ext") else None,
                geo=load_geo_sources(df, [cfg["geo"]]) if cfg.get("geo") else None)
    Xfit, Xapp, ci, yfit, off, info = build_mats(pack, cfg, fit_idx, apply_idx, 0, keep_state=True)
    check_schema(cfg, [(Xfit, Xapp)], txt)
    state = dict(te_tables=info["te_tables"], text=dict(vec=info["text"]["vec"], svd=info["text"]["svd"]) if "text" in info else None)
    return Xfit, Xapp, ci, yfit, pack, state


def make_serving(df, fit_idx, cfg, Xfit, ci, pack, state):
    """Everything predictor.py needs to transform a new listing exactly as the final model's apply rows: the fitted
    objects of `state` (not refitted), the category lists and coordinate centres computed by base_table / load_geo on
    df, the schema of Xfit, the external key tables and the SHA-256 of the lookup files read at scoring time."""
    sim_cols = ["source", "province", "district_old", "ward", "street", "property_type", "land_area_m2", "num_floors",
                "price_vnd", "title"]
    sim = df.iloc[fit_idx][sim_cols].reset_index(drop=True)
    g = pack.geo[cfg["geo"]] if cfg.get("geo") else None
    sim["lat"] = g.lat.values[fit_idx] if g is not None else np.nan
    sim["lon"] = g.lon.values[fit_idx] if g is not None else np.nan
    ext_tabs = ext_model = None
    if cfg.get("ext"):
        ext_tabs = {f[len("ext_prior_"):-4]: pd.read_csv(os.path.join(_PROC, f)) for f in SERVING_PRIOR}
    if cfg.get("ext") == "all_model":
        ext_model = dict(te_d=pd.read_csv(os.path.join(_PROC, "ext_model_te_district.csv")).set_index("key").te_d.to_dict(),
                         te_s=pd.read_csv(os.path.join(_PROC, "ext_model_te_street.csv")).set_index("key"),
                         meta=json.load(open(os.path.join(_PROC, "ext_model_meta.json"))))
    return dict(cfg=cfg, cols=list(Xfit.columns), dtypes=[str(t) for t in Xfit.dtypes], cat_idx=list(ci),
                te_inference_tables=state["te_tables"], text=state["text"],
                categories={c: list(pd.Categorical(df[c].astype("string")).categories) for c in CATS},
                centres=g.attrs["centres"] if g is not None else None, ext_tabs=ext_tabs, ext_model=ext_model,
                similar=sim, lookups=serving_lookups(cfg), n_fit_rows=len(fit_idx))


def segments(y_log, p_log):
    true, pred = np.digitize(np.exp(y_log), SEG), np.digitize(np.exp(p_log), SEG)
    cm = confusion_matrix(true, pred, labels=[0, 1, 2])
    f1 = f1_score(true, pred, average=None, labels=[0, 1, 2], zero_division=0)
    return pd.DataFrame([dict(cuts="3 / 10 ty", accuracy=accuracy_score(true, pred), macro_f1=f1.mean(), f1_low=f1[0],
                              f1_mid=f1[1], f1_high=f1[2], adjacent_acc=1 - (cm[0, 2] + cm[2, 0]) / cm.sum(),
                              confusion_rows_true=json.dumps(cm.tolist()))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(QC, "s2", "final_test"))
    ap.add_argument("--model-file", default=MODEL_FILE)
    ap.add_argument("--n-jobs", type=int, default=5)
    ap.add_argument("--threads-per-fit", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)  # the test set is scored once: never into an existing directory
    conf = read_config()
    cfg, model, params, seeds = conf["features"], conf["model"], conf["catboost_te"], conf["final"]["seeds"]
    t0 = time.time()
    manifest = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), config_md5=md5(CONFIG), code_sha256=code_hash(),
                    housing_merged_md5=md5(os.path.join(PROC, "housing_merged.csv")),
                    split_md5=md5(os.path.join(QC, "model_split.csv")),
                    ext={f: md5(os.path.join(EXT_DIR, f)) for f in ("ext_prior.csv", "ext_model.csv")},
                    model=model, params=params, seeds=seeds, status="running")
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    lookups = serving_lookups(cfg)  # checked before any fit: the saved model must be usable for new listings
    missing = [k for k, v in lookups.items() if v is None]
    if missing:
        raise FileNotFoundError(f"lookup files needed to score new listings are missing: {missing}")

    df = load()
    dev, test = holdout(df)
    Xdev, Xte, ci, ydev, pack, state = final_matrices(df, dev, test, cfg)
    cols = list(Xdev.columns)
    if len(cols) != conf["final"]["n_features"]:
        raise ValueError(f"{len(cols)} feature columns, expected {conf['final']['n_features']}")
    print(f"features: {len(cols)} columns, dev {len(dev)} rows, test {len(test)} rows, {time.time()-t0:.0f}s", flush=True)

    out = Parallel(n_jobs=a.n_jobs)(delayed(fit_predict)(model, params, Xdev, ydev, Xte, ci, seed=s,
                                                         threads=a.threads_per_fit, return_model=True) for s in seeds)
    pred = np.mean([p for p, _ in out], 0)
    serving = make_serving(df, dev, cfg, Xdev, ci, pack, state)
    if serving["lookups"] != lookups:
        raise ValueError("lookup files changed during the run")
    # models and serving state in ONE file: they cannot come from two different fits
    joblib.dump(dict(estimators={s: m for s, (_, m) in zip(seeds, out)}, columns=cols, cat_idx=ci, cfg=cfg, model=model,
                     params=params, seeds=seeds, config_md5=manifest["config_md5"], code_sha256=manifest["code_sha256"],
                     run_started=manifest["started"], serving=serving),
                a.model_file, compress=3)

    # ---- the one test evaluation -------------------------------------------------------------------------------
    y = np.log(df.price_vnd.values.astype(float))[test]
    dte = df.iloc[test].reset_index(drop=True)
    res = [dict(setting=f"S2 final ({model} x {len(seeds)} seeds)", n_test=len(test), **metrics(y, pred))]
    res += [dict(setting=f"single seed {s}", n_test=len(test), **metrics(y, p)) for s, (p, _) in zip(seeds, out)]
    pd.DataFrame(res).to_csv(os.path.join(a.out, "test_metrics.csv"), index=False)
    parts = []
    if cfg.get("geo"):
        lvl = pack.geo[cfg["geo"]].geo_level.values[test]
        parts.append(breakdown(y, pred, np.where(lvl <= 1, "street", np.where(lvl == 2, "ward", "district_or_worse")),
                               "coordinate_level"))
    bd = pd.concat([breakdown(y, pred, price_deciles(y), "price_decile"),
                    breakdown(y, pred, np.array(SEG_NAMES)[np.digitize(np.exp(y), SEG)], "price_segment"),
                    breakdown(y, pred, province_group(dte.province.values), "province_group"),
                    breakdown(y, pred, dte.province.values, "province"),
                    breakdown(y, pred, dte.source.values, "source"),
                    breakdown(y, pred, dte.property_type.values, "property_type")] + parts, ignore_index=True)
    bd.to_csv(os.path.join(a.out, "test_breakdown.csv"), index=False)
    segments(y, pred).to_csv(os.path.join(a.out, "test_segments.csv"), index=False)
    pd.DataFrame({"listing_uid": dte.listing_uid, "y_log": y, "pred_log": pred,
                  **{f"pred_log_s{s}": p for s, (p, _) in zip(seeds, out)}}).to_csv(
        os.path.join(a.out, "test_predictions.csv"), index=False)
    manifest.update(status="complete", n_features=len(cols), columns=cols, model_file=os.path.relpath(a.model_file, PROC),
                    model_file_md5=md5(a.model_file), serving_lookups_sha256=serving["lookups"], seconds=round(time.time() - t0),
                    outputs_md5={f: md5(os.path.join(a.out, f)) for f in
                                 ("test_metrics.csv", "test_breakdown.csv", "test_segments.csv", "test_predictions.csv")})
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print(pd.DataFrame(res)[["setting", "medAPE", "within10", "within20", "R2", "MAE_trieu"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
