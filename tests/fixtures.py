"""Synthetic fixture shared by the tests (no real listing, no CatBoost fit unless a test says so).

The data set: 120 rows, two rows per house group, rows 100-119 play the held-out part. Coordinates and external tables
are synthetic tables with the pipeline's column names. `run()` executes run_ablation.main on the fixture with a
constant "fit" (mean of the train target).
"""
import io
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model import run_ablation as runner, text_model as text  # noqa: E402
from src.model.extra import COORD_COLS, Pack  # noqa: E402
from src.model.features import CATS, LOC, NUMS, TICKS, base_table  # noqa: E402

TE5 = ["province", "district", "ward", "street", "street_d"]
DEV, HELD = np.arange(100), np.arange(100, 120)


def fixture():
    n = 120
    i = np.arange(n)
    d = pd.DataFrame({c: np.ones(n) for c in NUMS + TICKS})
    for col in set(LOC + CATS):
        d[col] = "common"
    d["province"] = np.where(i >= 100, "new", "known")
    d["district_old"] = np.where(i % 2 == 0, "d1", "d2")
    d["street"] = np.where(i % 7 == 0, None, "street")
    d["width_m"] = np.where(i % 3 == 0, np.nan, 4)
    d["title"] = [f"listing token{k % 12} building group{k % 9}" for k in i]
    d["description"] = "large garden near town"
    d["split_group"] = i // 2
    d["listing_uid"] = i
    d["price_vnd"] = np.exp(20 + np.sin(i) * .1)
    d.index = i * 3 + 17
    return d


def geo_table(n, shift=0.0):
    i = np.arange(n)
    g = pd.DataFrame({"lat": 10 + i * .001 + shift, "lon": 106 + i * .001 + shift, "dist_centre_km": i * 1.,
                      "rot45_a": i * 1., "rot45_b": i * 1., "geo_level": i * 0})[COORD_COLS]
    g.attrs["centres"] = {"known": (10.0, 106.0)}  # as extra.finish_geo records it
    return g


def ext_table(n, transfer=True):
    t = pd.DataFrame({"ext_d_med": np.arange(n, dtype=float)})
    return t.assign(ext_model_z=1., ext_model_price_log=22.) if transfer else t


def make_pack(d, y=None):
    X, keys, txt = base_table(d)
    return Pack(X, keys, np.log(d.price_vnd.to_numpy()) if y is None else y, d.split_group.to_numpy(), txt,
                text.prepare(d), ext=ext_table(len(d)), geo={"old": geo_table(len(d))})


def config(**updates):
    """The S2 feature configuration of config/s2.json, with updates."""
    return dict(runner.read_config()["features"], **updates)


def write_config(folder, **updates):
    """A copy of config/s2.json with top-level updates (None removes the key); returns its path."""
    conf = runner.read_config()
    for k, v in updates.items():
        if v is None:
            conf.pop(k, None)
        else:
            conf[k] = v
    p = Path(folder, "s2_test.json")
    p.write_text(json.dumps(conf))
    return str(p)


def mean_fit(model, params, Xtr, ytr, Xva, ci, seed, threads, offset):
    return np.full(len(Xva), np.mean(ytr)) + offset


def run(out, names, seeds=(0, 1), ext_calls=None, geo_calls=None, geo=None, fit=mean_fit, config_path=None):
    """run_ablation.main on the fixture. ext_calls / geo_calls record what the runner asks the loaders for."""
    d = fixture().reset_index(drop=True)

    def ext_for(d_, folder, transfer=True):
        if ext_calls is not None:
            ext_calls.append(transfer)
        return ext_table(len(d_), transfer)

    def geo_for(d_, sources):
        if geo_calls is not None:
            geo_calls.append(list(sources))
        tables = geo or {"old": geo_table(len(d_)), "new": geo_table(len(d_), 0.01)}
        return {s: tables[s] for s in sources}

    argv = ["run_ablation.py", "--configs", names, "--seeds", *map(str, seeds), "--n-jobs", "1", "--out", str(out)]
    patches = dict(load=lambda: d, holdout=lambda df: (DEV, HELD), load_geo_sources=geo_for, load_ext=ext_for,
                   fit_task=fit)
    if config_path:
        patches["CONFIG"] = config_path
    with patch.multiple(runner, **patches), patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
        runner.main()


def manifest(out):
    return json.loads(Path(out, "manifest.json").read_text())


def md5(p):
    return runner.md5(str(p))


os.environ.setdefault("OMP_NUM_THREADS", "1")
