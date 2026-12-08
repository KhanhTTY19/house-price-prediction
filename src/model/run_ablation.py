#!/usr/bin/env python
"""Dev-only comparison runs of the final pipeline S2 (no test rows are read or scored).

Same dev split and grouped folds (5 folds by split_group x seeds 0, 1, 2) for every configuration:
  A       structured + target encoding + TF-IDF/SVD text           (no coordinates, no external data)
  B       A + coordinates built from the address                   (geo "old")
  B_own   A + the listing's own coordinates, same 6 columns as B   (geo "new"; control for the built ones)
  S4      B + external price prior                                 (= step C)
  S2      S4 + transfer model                                      (= step D, the final feature set, 111 columns)
  M_<m>   the method comparison: base, ols, ridge, dtree, rf, xgb, cat_te on the step-A features, each with its
          baseline parameters of config/s2.json (from the earlier random search, NOT re-tuned on these features)
A-D and B_own use the stage-4 CatBoost-TE parameters of config/s2.json.

One run = one output directory that must not contain results yet; nothing from an earlier run is read. The input
hashes (code, data, split, lookup tables, params, seeds, folds) are written BEFORE any fit and checked again at the end.
    python src/model/run_ablation.py --out data/processed/qc/s2/<name> --configs A,B,B_own,S4,S2
Outputs in --out: manifest.json, results.csv (per setting x seed), folds.csv (per setting x seed x fold),
fold_map.csv, oof/<setting>.csv.gz, ablation.log.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.model.data import FORBIDDEN, PROC, QC, ROOT, group_folds, holdout, load  # noqa: E402
from src.model.evaluate import metrics  # noqa: E402
from src.model.extra import COORD_COLS, PRIOR, TRANSFER, Pack, build_mats, load_ext, load_geo_sources  # noqa: E402
from src.model.features import base_table  # noqa: E402
from src.model.models import METHODS, fit_predict  # noqa: E402
from src.model.text_model import prepare  # noqa: E402

CONFIG = os.path.join(ROOT, "config", "s2.json")
EXT_DIR = PROC  # external prior + transfer tables without time shift (src/model/tables)
# geo tables read by extra.old_coords (built coordinates). ext_listings_coords.csv is not read by S2 (it fed the removed
# external k-NN branch) but stays hashed: the manifests of the stored runs record it and the validators compare them
# with the current files.
GEO_FILES = ("geocode_streets.csv", "geocode_wards.csv", "osm_streets.csv", "street_coords_ext.csv", "ext_listings_coords.csv")
OUTPUTS = ("manifest.json", "results.csv", "folds.csv")
K = 5


def md5(path):
    if not os.path.exists(path):
        return None
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def code_hash():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    h = hashlib.sha256()
    for f in sorted(glob.glob(os.path.join(root, "src", "**", "*.py"), recursive=True)):
        h.update(os.path.relpath(f, root).encode())
        with open(f, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


def read_config(path=None):
    with open(path or CONFIG) as fh:
        return json.load(fh)


def check_schema(cfg, mats, flags=()):
    """Both directions: the blocks the config asks for are present, the blocks it switches off are absent; the same
    ordered, unique columns with the same dtypes in every fold and in train / apply."""
    cols = list(mats[0][0].columns)
    if len(cols) != len(set(cols)):
        raise ValueError("duplicated feature names")
    dt = list(mats[0][0].dtypes)
    for m in mats:
        for frame in (m[0], m[1]):
            if list(frame.columns) != cols:
                raise ValueError("feature columns differ between folds or between train and apply")
            if list(frame.dtypes) != dt:
                raise ValueError("feature dtypes differ between folds or between train and apply")
    bad = [c for c in cols if c in FORBIDDEN or c.startswith("rental_income")]
    if bad:
        raise ValueError(f"forbidden columns in the features: {bad}")
    ext = cfg.get("ext")
    blocks = {  # block -> (wanted by the config, its columns)
        "txt_svd": (cfg.get("text") == "svd", [c for c in cols if c.startswith("txt_svd")]),
        "ext_prior": (ext is not None, [c for c in cols if c.startswith("ext_") and not c.startswith("ext_model")]),
        "ext_model": (ext == "all_model", [c for c in cols if c.startswith("ext_model")]),
        "coords": (bool(cfg.get("geo")), [c for c in cols if c in COORD_COLS]),
    }
    expected_n = {"txt_svd": 20, "ext_model": 2, "coords": len(COORD_COLS)}
    for name, (want, have) in blocks.items():
        if want and not have:
            raise ValueError(f"block {name} is required by the config but absent")
        if not want and have:
            raise ValueError(f"block {name} is switched off but present: {have[:3]}")
        if want and name in expected_n and len(have) != expected_n[name]:
            raise ValueError(f"block {name}: {len(have)} columns, expected {expected_n[name]}")
    lost = [c for c in flags if c not in cols]  # the regex text flags stay in every configuration
    if lost:
        raise ValueError(f"baseline text flags missing: {lost[:3]}")
    return cols


def configs(conf=None):
    """Named feature configurations, the learner + parameters of each configuration that is not the stage-4
    CatBoost-TE, and the stage-4 learner + parameters."""
    conf = conf or read_config()
    model, params = conf["model"], conf["stage4_params"]
    s2 = dict(conf["features"])
    step_a = {k: v for k, v in s2.items() if k not in ("geo", "ext")}
    CFG = {
        "A": step_a,
        "B": dict(step_a, geo="old"),
        "B_own": dict(step_a, geo="new"),
        "S4": dict(s2, ext="all"),
        "S2": s2,
    }
    RUN = {}  # configuration -> (learner, parameters) when it is not the stage-4 CatBoost-TE
    for mdl in METHODS:
        if mdl != "base" and mdl not in conf["baselines"]:
            continue
        CFG[f"M_{mdl}"] = step_a
        RUN[f"M_{mdl}"] = (mdl, {} if mdl == "base" else conf["baselines"][mdl])
    return CFG, RUN, model, params


def nonfinite(mm):
    """Names of the metrics that are NaN or infinite (price-scale metrics can overflow although log predictions are finite)."""
    return [k for k, v in mm.items() if not np.isfinite(v)]


def fit_task(model, params, Xtr, ytr, Xva, ci, seed, threads, offset):
    return fit_predict(model, params, Xtr, ytr, Xva, ci, seed=seed, threads=threads) + offset


def run_fit(model, params, m, seed, threads, log_area_va):
    """One fold: the district baseline (district encoding of log price per m2 + log area, no learning) or a learner."""
    if model == "base":
        return m[1]["te_district"].values + log_area_va
    return fit_task(model, params, m[0], m[3], m[1], m[2], seed, threads, m[4])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", required=True)
    ap.add_argument("--out", required=True, help="fresh output directory")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--threads-per-fit", type=int, default=5)
    a = ap.parse_args()
    out = a.out
    os.makedirs(out, exist_ok=True)
    old = [f for f in OUTPUTS if os.path.exists(os.path.join(out, f))]
    if old:  # one run per directory: never mix or overwrite the results of another run
        raise FileExistsError(f"{out} already holds results {old}; use a new --out directory")
    logf = open(os.path.join(out, "ablation.log"), "a")

    def log(*m):
        s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in m)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    CFG, RUN, model, params = configs()
    names = [x for x in a.configs.split(",") if x]
    cmp_ = [nm for nm in names if nm.startswith("M_")]
    if cmp_:  # the method comparison is all seven methods with their baseline parameters, never a silent subset
        want = [f"M_{mdl}" for mdl in METHODS]
        no_params = [w for w in want if w not in CFG]
        if no_params:
            raise ValueError(f"method comparison: baseline parameters missing for {no_params} (config/s2.json)")
        if sorted(cmp_) != sorted(want):
            raise ValueError(f"method comparison needs all {len(want)} methods; missing {sorted(set(want) - set(cmp_))}")
    if len(names) != len(set(names)) or any(nm not in CFG for nm in names):
        raise ValueError(f"unknown or repeated configuration names: {names}")
    run_of = {nm: RUN.get(nm, (model, params)) for nm in names}
    need_ext = any(CFG[nm].get("ext") for nm in names)
    need_transfer = any(CFG[nm].get("ext") == "all_model" for nm in names)

    def inputs():
        """Everything a result depends on, hashed; computed before the fits and again after them."""
        return dict(code_sha256=code_hash(), housing_merged_md5=md5(os.path.join(PROC, "housing_merged.csv")),
                    split_md5=md5(os.path.join(QC, "model_split.csv")),
                    ext={"dir": EXT_DIR, PRIOR: md5(os.path.join(EXT_DIR, PRIOR)),
                         TRANSFER: md5(os.path.join(EXT_DIR, TRANSFER)) if need_transfer else "not used"} if need_ext else {},
                    geo={f: md5(os.path.join(PROC, "..", "external", f)) for f in GEO_FILES},
                    model_params={nm: run_of[nm] for nm in names}, seeds=a.seeds, n_folds=K,
                    config_md5=md5(CONFIG))

    run_id = time.strftime("%Y%m%d-%H%M%S")
    manifest = dict(run_id=run_id, out=out, configs={nm: dict(cfg=CFG[nm], model=run_of[nm][0], params=run_of[nm][1])
                                                     for nm in names},
                    inputs=inputs(), status="running")

    def save_manifest():
        with open(os.path.join(out, "manifest.json.tmp"), "w") as fh:
            json.dump(manifest, fh, indent=1, default=str)
        os.replace(os.path.join(out, "manifest.json.tmp"), os.path.join(out, "manifest.json"))

    save_manifest()
    log("=" * 80)
    log("run_ablation start", vars(a), "| stage-4 model", model, params, "| run", run_id)

    df = load()
    dev, _ = holdout(df)
    d = df.iloc[dev].reset_index(drop=True)
    if pd.Index(d.listing_uid).duplicated().any():
        raise ValueError("duplicated listing_uid in the dev rows")
    y = np.log(d.price_vnd.values.astype(float))
    groups = d.split_group.values
    n = len(d)
    X, keys, txt = base_table(d)
    geo = load_geo_sources(d, ["old", "new"] if any(CFG[nm].get("geo") == "new" for nm in names) else ["old"])
    ext = load_ext(d, EXT_DIR, transfer=need_transfer) if need_ext else None
    pack = Pack(X, keys, y, groups, txt, prepare(d), ext=ext, geo=geo)
    folds = {s: group_folds(groups, K, s) for s in a.seeds}
    fmap = pd.DataFrame({"listing_uid": d.listing_uid.values, **{f"fold_s{s}": folds[s] for s in a.seeds}})
    fmap.to_csv(os.path.join(out, "fold_map.csv"), index=False)
    manifest["fold_map_md5"] = md5(os.path.join(out, "fold_map.csv"))
    o_tr = {(s, f): np.where(folds[s] != f)[0] for s in a.seeds for f in range(K)}
    o_va = {(s, f): np.where(folds[s] == f)[0] for s in a.seeds for f in range(K)}
    par = Parallel(n_jobs=a.n_jobs)
    os.makedirs(os.path.join(out, "oof"), exist_ok=True)
    rows, frows = [], []
    cache = {}  # the method comparison shares one feature build
    keys_ = [(s, f) for s in a.seeds for f in range(K)]
    log_area = X["log_area"].values
    for nm in names:
        cfg = CFG[nm]
        mdl, prm = run_of[nm]
        t0 = time.time()
        ck = json.dumps(cfg, sort_keys=True, default=str)
        if ck not in cache:
            cache = {ck: par(delayed(build_mats)(pack, cfg, o_tr[k], o_va[k], k[0]) for k in keys_)}
        mats = cache[ck]
        cols = check_schema(cfg, mats, txt)
        preds = par(delayed(run_fit)(mdl, prm, m, s, a.threads_per_fit, log_area[o_va[(s, f)]])
                    for (s, f), m in zip(keys_, mats))
        oof = []
        for s in a.seeds:
            p, visits = np.full(n, np.nan), np.zeros(n, int)
            for (s2, f), pr in zip(keys_, preds):
                if s2 == s:
                    pr = np.asarray(pr, float)
                    if pr.shape != (len(o_va[(s, f)]),):
                        raise ValueError(f"{nm} seed {s} fold {f}: prediction shape {pr.shape}")
                    p[o_va[(s, f)]] = pr
                    visits[o_va[(s, f)]] += 1
            if not (visits == 1).all() or not np.isfinite(p).all():
                raise ValueError(f"{nm} seed {s}: every dev row needs exactly one finite out-of-fold prediction")
            mm = metrics(y, p)
            bad = nonfinite(mm)
            if bad:  # reported, never clipped: the price-scale metrics overflow when exp(prediction) is huge
                log(f"WARNING {nm} ({mdl}) seed {s}: non-finite metrics {bad}; max |pred_log| {np.abs(p).max():.3g}")
            rows.append(dict(setting=nm, model=mdl, seed=s, n_features=len(cols), run_id=run_id,
                             **mm, nonfinite_metrics=",".join(bad)))
            oof.append(pd.DataFrame({"listing_uid": d.listing_uid.values, "seed": s, "fold": folds[s], "pred_log": p}))
        for (s, f), pr in zip(keys_, preds):
            mm = metrics(y[o_va[(s, f)]], pr)
            bad = nonfinite(mm)
            if bad:
                log(f"WARNING {nm} ({mdl}) seed {s} fold {f}: non-finite metrics {bad}")
            frows.append(dict(setting=nm, seed=s, fold=f, n=len(o_va[(s, f)]), medAPE=mm["medAPE"], within20=mm["within20"],
                              nonfinite_metrics=",".join(bad), run_id=run_id))
        opath = os.path.join(out, "oof", f"{nm}.csv.gz")
        pd.concat(oof).to_csv(opath, index=False)
        manifest["configs"][nm].update(n_features=len(cols), columns=cols,
                                       columns_sha256=hashlib.sha256("\n".join(cols).encode()).hexdigest(),
                                       dtypes=[str(t) for t in mats[0][0].dtypes], oof=os.path.relpath(opath, out),
                                       oof_md5=md5(opath))
        pd.DataFrame(frows).to_csv(os.path.join(out, "folds.csv"), index=False)
        pd.DataFrame(rows).to_csv(os.path.join(out, "results.csv"), index=False)
        save_manifest()
        r = pd.DataFrame(rows)
        log(f"{nm:28s} medAPE {r[r.setting == nm].medAPE.mean()*100:.2f}% (seeds {[round(v*100, 2) for v in r[r.setting == nm].medAPE]}) "
            f"| {len(cols)} features | {time.time()-t0:.0f}s")
    logf.close()
    after = inputs()
    if after != manifest["inputs"]:
        manifest["status"] = "invalid: inputs changed during the run"
        save_manifest()
        raise RuntimeError("code, data or lookup tables changed during the run; results are not usable")
    manifest["status"] = "complete"
    manifest["outputs_md5"] = {f: md5(os.path.join(out, f)) for f in ("results.csv", "folds.csv", "fold_map.csv")}
    save_manifest()
    print("run_ablation done", run_id, flush=True)


if __name__ == "__main__":
    main()
