"""Preflight of the final training (no fit). Exit code != 0 when a check fails."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
from src.model.data import PROC, QC, holdout, load
from src.model.run_ablation import md5, read_config
from src.model.extra import serving_lookups
ok = []
def check(name, cond, detail=""):
    ok.append(bool(cond)); print(("OK   " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)
conf = read_config()
cfg, cb, fin = conf["features"], conf["catboost_te"], conf["final"]
T0 = {"depth": 10, "learning_rate": 0.03, "iterations": 3000, "l2_leaf_reg": 1.0, "random_strength": 1.0}
check("T0 parameters", cb == T0, cb)
chosen = json.load(open(os.path.join(QC, "s2", "tune_chosen.json")))
check("T0 = tune_chosen.json, learner cat_te", chosen["params"] == cb and chosen["setting"] == "T0" and conf["model"] == "cat_te", chosen["setting"])
check("seeds 0-4", fin["seeds"] == [0, 1, 2, 3, 4], fin["seeds"])
check("n_features 111", fin["n_features"] == 111)
m = json.load(open(os.path.join(QC, "s2", "tune_verify", "manifest.json")))["inputs"]
check("housing_merged.csv = data of the accepted runs", md5(os.path.join(PROC, "housing_merged.csv")) == m["housing_merged_md5"])
check("model_split.csv = split of the accepted runs", md5(os.path.join(QC, "model_split.csv")) == m["split_md5"])
ext_ok = all(md5(os.path.join(PROC, f)) == h for f, h in m["ext"].items() if f != "dir" and h != "not used")
check("ext_prior.csv / ext_model.csv = accepted runs", ext_ok)
geo_ok = all(md5(os.path.join(PROC, "..", "external", f)) == h for f, h in m["geo"].items() if h)
check("geo tables = accepted runs", geo_ok)
df = load(); dev, test = holdout(df)
check("data v2 26282 x 77", df.shape == (26282, 77), df.shape)
check("22327 dev / 3955 test", (len(dev), len(test)) == (22327, 3955), (len(dev), len(test)))
check("no split_group on both sides", not set(df.split_group.values[dev]) & set(df.split_group.values[test]))
lk = serving_lookups(cfg)
check("serving lookup files present", all(v is not None for v in lk.values()), len(lk))
check("output dir and model file do not exist", not os.path.exists(os.path.join(QC, "s2", "final_test")) and not os.path.exists(os.path.join(PROC, "model_final_s2.joblib")))
print("PREFLIGHT", "PASSED" if all(ok) else "FAILED"); sys.exit(0 if all(ok) else 1)
