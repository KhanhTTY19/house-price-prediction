#!/usr/bin/env python
"""Local hyper-parameter search of CatBoost-TE on the final pipeline S2 (dev only; no test row is read or scored).

S2 features (TE + regex flags + TF-IDF/SVD + built coordinates + external prior + transfer model without the time
shift) exactly as run_ablation builds them, the same grouped folds (group_folds by seed). Every setting (depth,
learning_rate, l2_leaf_reg, iterations; random_strength 1, other CatBoost defaults) is a separate fit with its own
iteration count. Reading a shorter model from a longer fit (ntree_end) is NOT used: `--mode staged_check` showed on
the dev data that the first k trees of an N-tree fit differ from a k-tree fit. No early stopping: the iteration count is
a grid value chosen on the same CV as the other parameters.

    python src/model/run_tune.py --mode fit --out DIR --settings T0,T1 --seeds 0 [--folds 0] [--iterations 300 (timing probe)]
    python src/model/run_tune.py --mode select --runs SCREEN_DIR --out FILE      (top-3 points of seed 0 + old control)
    python src/model/run_tune.py --mode choose --runs SCREEN_DIR VERIFY_DIR --candidates FILE --out FILE
A run with a fold subset or an --iterations override is a timing probe: status "probe_only", never usable by select /
choose. select / choose re-check every input run (registered settings with their exact parameters, seeds, all 5 folds,
one finite out-of-fold prediction per dev listing and seed that matches the fold map, finite metrics, hashes, the
candidate file's link to the screening run) and refuse anything incomplete.
    python src/model/run_tune.py --mode staged_check --out DIR
fit outputs in --out: manifest.json, results.csv (setting x iterations x seed, validation metrics + mean train
metrics of the folds + fit seconds), folds.csv, fold_map.csv, oof/<setting>_it<k>.csv.gz, tune.log.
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
from src.model.data import PROC, QC, group_folds, holdout, load  # noqa: E402
from src.model.evaluate import metrics  # noqa: E402
from src.model.extra import PRIOR, TRANSFER, Pack, build_mats, load_ext, load_geo_sources  # noqa: E402
from src.model.features import base_table  # noqa: E402
from src.model.models_boosting import _cat_strings, fit as boost_fit  # noqa: E402
from src.model.run_ablation import EXT_DIR, GEO_FILES, K, check_schema, code_hash, configs, md5  # noqa: E402
from src.model.text_model import prepare  # noqa: E402

FIXED = dict(random_strength=1.0)
# T0 = the parameters of the earlier tuning (round 3, D102; config/s2.json "catboost_te"). Learning rate and tree count move together
# (0.05 x 2000, 0.03 x 3000, 0.02 x 4000) plus one longer run at the old rate; l2 10 was 2nd / 3rd in the old search.
SETTINGS = {
    "T0": dict(depth=10, learning_rate=0.03, l2_leaf_reg=1.0, iterations=3000),
    "T1": dict(depth=10, learning_rate=0.02, l2_leaf_reg=1.0, iterations=4000),
    "T2": dict(depth=10, learning_rate=0.05, l2_leaf_reg=1.0, iterations=2000),
    "T3": dict(depth=10, learning_rate=0.03, l2_leaf_reg=10.0, iterations=3000),
    "T4": dict(depth=10, learning_rate=0.03, l2_leaf_reg=1.0, iterations=4000),
    "T5": dict(depth=8, learning_rate=0.03, l2_leaf_reg=1.0, iterations=3000),
    "T6": dict(depth=8, learning_rate=0.03, l2_leaf_reg=10.0, iterations=3000),
    "T7": dict(depth=8, learning_rate=0.05, l2_leaf_reg=3.0, iterations=2000),
    "T8": dict(depth=12, learning_rate=0.03, l2_leaf_reg=1.0, iterations=3000),
    "T9": dict(depth=12, learning_rate=0.03, l2_leaf_reg=10.0, iterations=3000),
}
OLD = ("T0", 3000)
KEEP_OLD_WITHIN = 0.001  # keep the old parameters if their 3-seed mean medAPE is within 0.1 point of the best


def params_of(setting, iters=None):
    return dict(SETTINGS[setting], **FIXED) if iters is None else dict(SETTINGS[setting], iterations=int(iters), **FIXED)


def dev_pack(cfg_name="S2"):
    """Dev rows, targets, groups and the Pack of one run_ablation configuration."""
    CFG, _, model, _ = configs()
    cfg = CFG[cfg_name]
    folder = EXT_DIR if cfg.get("ext") else None
    df = load()
    dev, _ = holdout(df)
    d = df.iloc[dev].reset_index(drop=True)
    y = np.log(d.price_vnd.values.astype(float))
    groups = d.split_group.values
    X, keys, txt = base_table(d)
    ext = load_ext(d, folder, transfer=(cfg["ext"] == "all_model")) if cfg.get("ext") else None
    pack = Pack(X, keys, y, groups, txt, prepare(d), ext=ext,
                geo=load_geo_sources(d, [cfg["geo"]]) if cfg.get("geo") else None)
    return d, y, groups, pack, cfg, folder, txt, model


def inputs(cfg, folder, seeds):
    return dict(code_sha256=code_hash(), housing_merged_md5=md5(os.path.join(PROC, "housing_merged.csv")),
                split_md5=md5(os.path.join(QC, "model_split.csv")),
                ext={"dir": folder, PRIOR: md5(os.path.join(folder, PRIOR)),
                     TRANSFER: md5(os.path.join(folder, TRANSFER)) if cfg.get("ext") == "all_model" else "not used"},
                geo={f: md5(os.path.join(PROC, "..", "external", f)) for f in GEO_FILES},
                cfg=cfg, seeds=seeds, n_folds=K, fixed=FIXED)


def fit_staged(prm, checkpoints, m, seed, threads):
    """One fold: CatBoost-TE trained with max(checkpoints) trees (models_boosting.fit, the pipeline's own call; the runs use
    one checkpoint = the setting's own tree count, staged_check uses two);
    validation and train predictions after each checkpoint."""
    Xtr, Xva, ci, ytr, off = m[0], m[1], m[2], m[3], m[4]
    from threadpoolctl import threadpool_limits
    t0 = time.time()
    with threadpool_limits(limits=threads):
        cb, Xva_c = boost_fit("cat", dict(prm, iterations=max(checkpoints)), Xtr, ytr, Xva, ci, seed, threads)
    sec = time.time() - t0
    Xtr_c = _cat_strings(Xtr, ci)
    va = {k: np.asarray(cb.predict(Xva_c, ntree_end=k), float) + off for k in checkpoints}
    tr = {k: np.asarray(cb.predict(Xtr_c, ntree_end=k), float) for k in checkpoints}
    return va, tr, sec, int(cb.tree_count_)


def mode_fit(a):
    out = a.out
    os.makedirs(out, exist_ok=False)  # one run per directory
    logf = open(os.path.join(out, "tune.log"), "a")

    def log(*msg):
        s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in msg)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    settings = [s for s in a.settings.split(",") if s]
    if any(s not in SETTINGS for s in settings) or len(set(settings)) != len(settings):
        raise ValueError(f"unknown or repeated settings {settings}")
    d, y, groups, pack, cfg, folder, txt, _ = dev_pack(a.config)
    n = len(d)
    folds_ = a.folds if a.folds is not None else list(range(K))
    run_id = time.strftime("%Y%m%d-%H%M%S")
    its = {st: a.iterations or SETTINGS[st]["iterations"] for st in settings}
    probe = a.iterations is not None or sorted(folds_) != list(range(K))
    manifest = dict(run_id=run_id, config=a.config, settings={s: params_of(s, its[s]) for s in settings},
                    folds=folds_, iterations_override=a.iterations, probe=probe,
                    inputs=inputs(cfg, folder, a.seeds), status="running")

    def save():
        with open(os.path.join(out, "manifest.json.tmp"), "w") as fh:
            json.dump(manifest, fh, indent=1, default=str)
        os.replace(os.path.join(out, "manifest.json.tmp"), os.path.join(out, "manifest.json"))

    save()
    log("run_tune fit", vars(a), "| run", run_id)
    fold_of = {s: group_folds(groups, K, s) for s in a.seeds}
    pd.DataFrame({"listing_uid": d.listing_uid.values, **{f"fold_s{s}": fold_of[s] for s in a.seeds}}).to_csv(
        os.path.join(out, "fold_map.csv"), index=False)
    keys_ = [(s, f) for s in a.seeds for f in folds_]
    o_tr = {k: np.where(fold_of[k[0]] != k[1])[0] for k in keys_}
    o_va = {k: np.where(fold_of[k[0]] == k[1])[0] for k in keys_}
    par = Parallel(n_jobs=a.n_jobs)
    t0 = time.time()
    mats = dict(zip(keys_, par(delayed(build_mats)(pack, cfg, o_tr[k], o_va[k], k[0]) for k in keys_)))
    cols = check_schema(cfg, list(mats.values()), txt)
    manifest.update(n_features=len(cols), columns=cols)
    save()
    log(f"features built: {len(cols)} columns, {time.time()-t0:.0f}s")
    # heaviest settings first so the parallel pool stays busy
    tasks = sorted([(st, k) for st in settings for k in keys_],
                   key=lambda t: -(2 ** SETTINGS[t[0]]["depth"]) * its[t[0]])
    res = par(delayed(fit_staged)(params_of(st), [its[st]], mats[k], k[0], a.threads_per_fit) for st, k in tasks)
    got = dict(zip(tasks, res))
    os.makedirs(os.path.join(out, "oof"), exist_ok=True)
    rows, frows = [], []
    for st in settings:
        for it in [its[st]]:
            oof = []
            for s in a.seeds:
                p, visits = np.full(n, np.nan), np.zeros(n, int)
                trm = []
                for f in folds_:
                    va, tr, sec, ntree = got[(st, (s, f))]
                    if ntree != it:
                        raise ValueError(f"{st} seed {s} fold {f}: {ntree} trees")
                    idx = o_va[(s, f)]
                    p[idx] = va[it]
                    visits[idx] += 1
                    mv, mt = metrics(y[idx], va[it]), metrics(y[o_tr[(s, f)]], tr[it])
                    trm.append(mt)
                    frows.append(dict(setting=st, iterations=it, seed=s, fold=f, n=len(idx), medAPE=mv["medAPE"],
                                      within20=mv["within20"], R2=mv["R2"], train_medAPE=mt["medAPE"],
                                      train_R2=mt["R2"], fit_sec=sec, run_id=run_id))
                done = visits == 1
                if len(folds_) == K and not (done.all() and np.isfinite(p).all()):
                    raise ValueError(f"{st} it {it} seed {s}: every dev row needs one finite out-of-fold prediction")
                mv = metrics(y[done], p[done])
                rows.append(dict(setting=st, seed=s, **params_of(st, it), n_rows=int(done.sum()),
                                 **mv, train_medAPE=np.mean([t["medAPE"] for t in trm]),
                                 train_R2=np.mean([t["R2"] for t in trm]),
                                 fit_sec_mean=np.mean([got[(st, (s, f))][2] for f in folds_]), run_id=run_id))
                oof.append(pd.DataFrame({"listing_uid": d.listing_uid.values[done], "seed": s,
                                         "fold": fold_of[s][done], "pred_log": p[done]}))
            opath = os.path.join(out, "oof", f"{st}_it{it}.csv.gz")
            pd.concat(oof).to_csv(opath, index=False)
            manifest.setdefault("oof_md5", {})[os.path.basename(opath)] = md5(opath)
        r = pd.DataFrame(rows)
        rs = r[r.setting == st]
        log(f"{st} {params_of(st, its[st])}: medAPE {rs.medAPE.mean()*100:.2f}% (train {rs.train_medAPE.mean()*100:.2f}%)"
            f" | fit {rs.fit_sec_mean.mean():.0f}s/fold")
    pd.DataFrame(rows).to_csv(os.path.join(out, "results.csv"), index=False)
    pd.DataFrame(frows).to_csv(os.path.join(out, "folds.csv"), index=False)
    if inputs(cfg, folder, a.seeds) != manifest["inputs"]:
        manifest["status"] = "invalid: inputs changed during the run"
        save()
        raise RuntimeError("code, data or lookup tables changed during the run")
    manifest["status"] = "probe_only" if probe else "complete"  # a timing probe is never a decision input
    manifest["outputs_md5"] = {f: md5(os.path.join(out, f)) for f in ("results.csv", "folds.csv", "fold_map.csv")}
    save()
    log(f"run_tune done {run_id} in {time.time()-t0:.0f}s (status {manifest['status']})")


METRIC_COLS = ["medAPE", "MAPE", "MAE_trieu", "MedAE_trieu", "RMSE_trieu", "within10", "within20", "R2", "RMSE_log",
               "train_medAPE", "train_R2"]
SCREEN_SEEDS, VERIFY_SEEDS = [0], [1, 2]


OUTPUTS = ("results.csv", "folds.csv", "fold_map.csv")  # hashes every decision run must carry (+ one per OOF file)
VAL_METRICS = ["medAPE", "MAPE", "MAE_trieu", "MedAE_trieu", "RMSE_trieu", "within10", "within20", "R2", "RMSE_log",
               "bias_med_pct", "bias_mean_pct"]  # recomputed from the OOF predictions; train_* are report-only
FOLD_METRICS = ["medAPE", "within20", "R2"]
RTOL = 1e-9  # stored CSV values vs recomputation from OOF (float round trip only)


def dev_truth(cfg_name):
    """The current dev rows of a configuration: listing_uid, log price, split groups and current input hashes."""
    d, y, groups, _, cfg, folder, _, _ = dev_pack(cfg_name)
    uid = pd.Index(d.listing_uid.values)
    if uid.duplicated().any() or uid.hasnans:
        raise ValueError("dev listing_uid duplicated or missing")
    return dict(uid=uid, y=pd.Series(y, index=uid), groups=np.asarray(groups), inputs=inputs(cfg, folder, []))


def _same(stored, recomputed):
    return np.allclose(np.asarray(stored, float), np.asarray(recomputed, float), rtol=RTOL, atol=1e-12)


def read_run(run, seeds, settings=None, truth=None):
    """A complete decision run, checked against the current dev rows (truth = dev_truth(config)):
    status complete (not a probe), all K folds, no iteration override, the expected seeds, registered settings with their
    exact parameters in the manifest and in results.csv, the current data / split / lookup-table hashes, every required
    output hash present and unchanged, the fold map = group_folds of the current dev rows per seed, fold sizes = the map,
    one finite out-of-fold prediction per dev listing and seed on its mapped fold, and every stored validation metric
    (per seed and per fold) equal to the metric recomputed from the OOF predictions joined to the dev targets by UID.
    Returns (manifest, results with the recomputed validation metrics, fold map)."""
    m = json.load(open(os.path.join(run, "manifest.json")))
    truth = truth or dev_truth(m["config"])
    uid, yv = truth["uid"], truth["y"]
    if m.get("status") != "complete" or m.get("probe") or m.get("iterations_override") is not None:
        raise ValueError(f"{run}: status {m.get('status')!r} (probe or incomplete runs cannot be used)")
    if sorted(m.get("folds", [])) != list(range(K)):
        raise ValueError(f"{run}: folds {m.get('folds')} != all {K} folds")
    if sorted(m["inputs"]["seeds"]) != sorted(seeds):
        raise ValueError(f"{run}: seeds {m['inputs']['seeds']} != {seeds}")
    if settings is not None and sorted(m["settings"]) != sorted(settings):
        raise ValueError(f"{run}: settings {sorted(m['settings'])} != {sorted(settings)}")
    for st, prm in m["settings"].items():
        if st not in SETTINGS or prm != params_of(st):
            raise ValueError(f"{run}: setting {st} has parameters {prm}, registered {params_of(st) if st in SETTINGS else None}")
    # code: screen and verify are compared with each other (choice_table); the lookup folder's path is not compared
    # (the tables are, by md5: the accepted runs read them from data/processed/ext_noshift_20261208 on the server)
    ignore = ("seeds", "code_sha256")
    norm = lambda x: json.loads(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != "dir"} if k == "ext" else v)
                                            for k, v in x.items() if k not in ignore}, default=str, sort_keys=True))
    if norm(m["inputs"]) != norm(truth["inputs"]):
        raise ValueError(f"{run}: data, split, lookup tables or feature configuration differ from the current inputs")
    for f in OUTPUTS:
        h = m.get("outputs_md5", {}).get(f)
        if h is None or md5(os.path.join(run, f)) != h:
            raise ValueError(f"{run}: {f} hash missing or {f} changed after the run")
    r = pd.read_csv(os.path.join(run, "results.csv"))
    fo = pd.read_csv(os.path.join(run, "folds.csv"))
    fmap = pd.read_csv(os.path.join(run, "fold_map.csv"))
    if fmap.listing_uid.duplicated().any() or len(fmap) != len(uid) or set(fmap.listing_uid) != set(uid):
        raise ValueError(f"{run}: fold map listings differ from the current dev rows")
    fm = fmap.set_index("listing_uid").reindex(uid)
    for s in seeds:
        if f"fold_s{s}" not in fm or not (fm[f"fold_s{s}"].values == group_folds(truth["groups"], K, s)).all():
            raise ValueError(f"{run}: fold map seed {s} differs from the grouped split of the current dev rows")
    n = len(uid)
    for st in m["settings"]:
        it = SETTINGS[st]["iterations"]
        rs = r[r.setting == st]
        if sorted(rs.seed) != sorted(seeds) or not (rs.iterations == it).all():
            raise ValueError(f"{run}: {st} results seeds {sorted(rs.seed)} / iterations {sorted(set(rs.iterations))}")
        for k, v in params_of(st).items():
            if k not in rs or not np.allclose(rs[k].values.astype(float), float(v), rtol=0, atol=0):
                raise ValueError(f"{run}: {st} results.csv {k} differs from the registered {v}")
        if not np.isfinite(rs[METRIC_COLS].values.astype(float)).all() or not (rs.n_rows == n).all():
            raise ValueError(f"{run}: {st} has non-finite metrics or results not on all {n} dev rows")
        fs = fo[fo.setting == st]
        name = f"{st}_it{it}.csv.gz"
        path = os.path.join(run, "oof", name)
        if md5(path) is None or md5(path) != m.get("oof_md5", {}).get(name):
            raise ValueError(f"{run}: out-of-fold file {name} missing, unhashed or changed")
        o = pd.read_csv(path)
        if set(o.seed) != set(seeds):
            raise ValueError(f"{run}: {st}: out-of-fold seeds {sorted(set(o.seed))} != {seeds}")
        for s in seeds:
            os_ = o[o.seed == s]
            if (len(os_) != n or os_.listing_uid.duplicated().any() or set(os_.listing_uid) != set(uid)
                    or not np.isfinite(os_.pred_log.values.astype(float)).all()):
                raise ValueError(f"{run}: {st} seed {s}: out-of-fold predictions incomplete, duplicated or non-finite")
            os_ = os_.set_index("listing_uid").reindex(uid)
            fold = os_.fold.values
            if not (fold == fm[f"fold_s{s}"].values).all():
                raise ValueError(f"{run}: {st} seed {s}: folds differ from the fold map")
            ff = fs[fs.seed == s].sort_values("fold")
            sizes = np.bincount(fold.astype(int), minlength=K)
            if ff.fold.tolist() != list(range(K)) or ff.n.tolist() != sizes.tolist() or not (ff.iterations == it).all():
                raise ValueError(f"{run}: {st} seed {s} folds {ff.fold.tolist()} sizes {ff.n.tolist()} != map {sizes.tolist()}")
            if not np.isfinite(ff[FOLD_METRICS + ["train_medAPE", "train_R2"]].values.astype(float)).all():
                raise ValueError(f"{run}: {st} seed {s}: non-finite fold metrics")
            p, y = os_.pred_log.values.astype(float), yv.values
            mv = metrics(y, p)
            row = rs.index[rs.seed == s][0]
            if not _same(r.loc[row, VAL_METRICS].values, [mv[k] for k in VAL_METRICS]):
                raise ValueError(f"{run}: {st} seed {s}: results.csv metrics differ from the out-of-fold predictions")
            r.loc[row, VAL_METRICS] = [mv[k] for k in VAL_METRICS]  # selection ranks the recomputed values
            for f, x in ff.iterrows():
                mf = metrics(y[fold == x.fold], p[fold == x.fold])
                if not _same(x[FOLD_METRICS].values, [mf[k] for k in FOLD_METRICS]):
                    raise ValueError(f"{run}: {st} seed {s} fold {x.fold}: folds.csv metrics differ from the OOF")
    return m, r, fmap


def candidates_from(r):
    """The pre-declared rule on the screening results: the 3 best (setting, iterations) by medAPE + the old control."""
    top = [(x.setting, int(x.iterations)) for x in r.sort_values(["medAPE", "setting"]).head(3).itertuples()]
    return top + ([OLD] if OLD not in top else [])


def mode_select(a):
    m, r, _ = read_run(a.runs[0], SCREEN_SEEDS, list(SETTINGS))  # r: medAPE recomputed from the OOF predictions
    cand = candidates_from(r)
    json.dump(dict(candidates=cand, rule="top-3 of the screening seed by medAPE + old control T0@3000",
                   screening_run=m["run_id"], screening_results_md5=m["outputs_md5"]["results.csv"]),
              open(a.out, "w"), indent=1)
    print("candidates:", cand, "| settings to verify:", sorted({c[0] for c in cand}))


def choice_table(screen, verify, candidates):
    """Validated 3-seed table of the candidates; refuses runs or candidate files that do not belong together."""
    truth = dev_truth(json.load(open(os.path.join(screen, "manifest.json")))["config"])
    m1, r1, f1 = read_run(screen, SCREEN_SEEDS, list(SETTINGS), truth)  # metrics recomputed from the OOF predictions
    c = json.load(open(candidates))
    cand = [tuple(x) for x in c["candidates"]]
    if c.get("screening_run") != m1["run_id"] or c.get("screening_results_md5") != m1["outputs_md5"]["results.csv"]:
        raise ValueError("the candidate file was not made from this screening run")
    if cand != candidates_from(r1):
        raise ValueError(f"candidates {cand} differ from the rule applied to the screening run {candidates_from(r1)}")
    m2, r2, f2 = read_run(verify, VERIFY_SEEDS, sorted({st for st, _ in cand}), truth)
    same = {k: v for k, v in m1["inputs"].items() if k != "seeds"} == {k: v for k, v in m2["inputs"].items() if k != "seeds"}
    if not same or m1.get("config") != m2.get("config"):
        raise ValueError("screening and verification runs differ in code, data, lookup tables or features")
    if set(f1.listing_uid) != set(f2.listing_uid):
        raise ValueError("screening and verification runs cover different dev listings")
    r = pd.concat([r1, r2])
    rows = []
    for st, it in cand:
        x = r[(r.setting == st) & (r.iterations == it)]
        if sorted(x.seed) != SCREEN_SEEDS + VERIFY_SEEDS:
            raise ValueError(f"{st}@{it}: seeds {sorted(x.seed)}")
        rows.append(dict(**params_of(st, it), setting=st, medAPE_mean=x.medAPE.mean(), medAPE_sd=x.medAPE.std(),
                         seeds=" ".join(f"{v*100:.2f}" for v in x.sort_values("seed").medAPE),
                         within10=x.within10.mean(), within20=x.within20.mean(), R2=x.R2.mean(), MAE_trieu=x.MAE_trieu.mean(),
                         MAPE=x.MAPE.mean(), train_medAPE=x.train_medAPE.mean(), fit_sec_mean=x.fit_sec_mean.mean()))
    return pd.DataFrame(rows).sort_values(["medAPE_mean", "setting"]), m1, m2


def mode_choose(a):
    """3-seed means of the candidates (screening seed 0 + verification seeds 1, 2 of the same code and inputs); the
    best one, unless the old configuration is within KEEP_OLD_WITHIN of it."""
    t, m1, m2 = choice_table(a.runs[0], a.runs[1], a.candidates)
    best = t.iloc[0]
    old = t[(t.setting == OLD[0]) & (t.iterations == OLD[1])].iloc[0]
    keep_old = old.medAPE_mean - best.medAPE_mean <= KEEP_OLD_WITHIN
    chosen = old if keep_old else best
    out = dict(setting=chosen.setting, iterations=int(chosen.iterations),
               params=params_of(chosen.setting), keep_old=bool(keep_old),
               rule=f"lowest 3-seed mean medAPE; keep the old T0@3000 if within {KEEP_OLD_WITHIN*100:.1f} pt",
               runs=[m1["run_id"], m2["run_id"]], candidates_file_md5=md5(a.candidates), table=t.to_dict("records"))
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    pd.set_option("display.width", 220)
    print(t.round(5).to_string(index=False))
    print("chosen:", out["setting"], out["iterations"], out["params"], "| kept old:", keep_old)


def mode_staged_check(a):
    """The first k trees of an N-tree fit = a k-tree fit (same seed, same data): fold 0 of seed 0, small settings."""
    os.makedirs(a.out, exist_ok=False)
    d, y, groups, pack, cfg, folder, txt, _ = dev_pack(a.config)
    fid = group_folds(groups, K, 0)
    tr, va = np.where(fid != 0)[0], np.where(fid == 0)[0]
    m = build_mats(pack, cfg, tr, va, 0)
    prm = dict(depth=6, learning_rate=0.05, l2_leaf_reg=1.0, **FIXED)
    full, _, _, _ = fit_staged(prm, [150, 300], m, 0, a.threads_per_fit)
    short, _, _, _ = fit_staged(prm, [150], m, 0, a.threads_per_fit)
    diff = float(np.abs(full[150] - short[150]).max())
    res = dict(params=prm, max_abs_diff_log=diff, identical=bool(diff < 1e-9), code_sha256=code_hash())
    json.dump(res, open(os.path.join(a.out, "staged_check.json"), "w"), indent=1)
    print(res)
    if not res["identical"]:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["fit", "select", "choose", "staged_check"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="S2")
    ap.add_argument("--settings", default="")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--folds", nargs="+", type=int, default=None)
    ap.add_argument("--iterations", type=int, default=None, help="override every setting's tree count (timing probe only)")
    ap.add_argument("--runs", nargs="+", default=[])
    ap.add_argument("--candidates", default=None)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--threads-per-fit", type=int, default=5)
    a = ap.parse_args()
    {"fit": mode_fit, "select": mode_select, "choose": mode_choose, "staged_check": mode_staged_check}[a.mode](a)


if __name__ == "__main__":
    main()
