"""Data-readiness check: honest model evaluation on data/processed/housing_merged.csv.

GroupKFold(5) by house_group_id, 3 seeds; baseline, Ridge, GBM with/without location target encoding,
segment errors, noise floor, label-shuffle and random-split sanity checks, learning curve, 80% interval calibration.
Run:  python src/model_check/readiness_check.py   (about 10 minutes; prints everything, saves model_check_results.csv)
Not part of the written report: a one-off check that the data is usable.
"""
import sys, warnings, json
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 220)
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
df = pd.read_csv(os.path.join(ROOT, "data", "processed", "housing_merged.csv"), low_memory=False)
df = df[df.price_vnd.notna() & df.land_area_m2.notna() & df.district_old.notna()].reset_index(drop=True)
y = np.log(df.price_vnd.values); lppm2 = np.log(df.price_vnd.values / df.land_area_m2.values)
print("rows", len(df), "groups", df.house_group_id.nunique())

NUMS = ["land_area_m2", "usable_area_m2", "width_m", "length_m", "num_floors", "num_bedrooms", "num_toilets", "road_width_m", "rental_income_vnd_month"]
CATS = ["property_type", "direction", "legal_status", "legal_level", "furnishing_status", "source", "province", "ward_type"]
TICKS = [c for c in ["has_dining_room", "has_kitchen", "has_rooftop", "has_parking", "alley_car_accessible", "shape_wide_back", "shape_narrow_back", "planning_affected",
                      "no_completion_permit", "dilapidated", "land_not_converted", "other_condition"] if c in df]
TXT = [c for c in df.columns if c.startswith("txt_")]
def num(c): return pd.to_numeric(df[c], errors="coerce")
X = pd.DataFrame({"log_area": np.log(df.land_area_m2)})
for c in NUMS[1:]:
    v = num(c); X[c] = np.log1p(v) if c in ("usable_area_m2", "rental_income_vnd_month") else v
    if df[c].isna().mean() > 0.02: X[c + "_na"] = df[c].isna().astype(int)
X["ratio_usable_land"] = num("usable_area_m2") / df.land_area_m2
for c in TICKS + TXT: X[c] = pd.to_numeric(df[c], errors="coerce")
CODE = {}
for c in CATS:
    X[c] = pd.Categorical(df[c].astype("string")).codes  # -1 for NaN; mapping unsupervised
FEAT_BASE = list(X.columns)
TXTCOLS = TXT
LOC = ["province", "district_old", "ward"]

def te_fit(tr_idx, smooth=10):
    """smoothed target encoding of log price/m2: ward -> district -> province -> global (hierarchy)"""
    g = lppm2[tr_idx].mean(); out = {}
    p = pd.DataFrame({"k": df.province.values[tr_idx], "t": lppm2[tr_idx]}).groupby("k").t.agg(["sum", "count"])
    pm = ((p["sum"] + smooth * g) / (p["count"] + smooth)).to_dict(); out["province"] = pm
    d = pd.DataFrame({"p": df.province.values[tr_idx], "k": df.district_old.values[tr_idx], "t": lppm2[tr_idx]}).groupby(["p", "k"]).t.agg(["sum", "count"])
    dm = {}
    for (pp, kk), r in d.iterrows():
        prior = pm.get(pp, g); dm[(pp, kk)] = (r["sum"] + smooth * prior) / (r["count"] + smooth)
    out["district"] = dm
    w = pd.DataFrame({"p": df.province.values[tr_idx], "d": df.district_old.values[tr_idx], "k": df.ward.values[tr_idx], "t": lppm2[tr_idx]}).groupby(["p", "d", "k"]).t.agg(["sum", "count"])
    wm = {}
    for (pp, dd, kk), r in w.iterrows():
        prior = dm.get((pp, dd), pm.get(pp, g)); wm[(pp, dd, kk)] = (r["sum"] + smooth * prior) / (r["count"] + smooth)
    out["ward"] = wm; out["g"] = g; out["n_ward"] = w["count"].to_dict()
    return out

def te_apply(t, idx):
    g = t["g"]; P = df.province.values[idx]; D = df.district_old.values[idx]; W = df.ward.values[idx]
    pv = np.array([t["province"].get(p, g) for p in P])
    dv = np.array([t["district"].get((p, d), pv[i]) for i, (p, d) in enumerate(zip(P, D))])
    wv = np.array([t["ward"].get((p, d, w), dv[i]) for i, (p, d, w) in enumerate(zip(P, D, W))])
    return np.c_[pv, dv, wv]

def te_oof(tr_idx, seed, k=5):
    """out-of-fold TE for the training rows (so the model does not see its own target through the encoding)"""
    out = np.zeros((len(tr_idx), 3)); kf = KFold(k, shuffle=True, random_state=seed)
    for a, b in kf.split(tr_idx):
        t = te_fit(tr_idx[a]); out[b] = te_apply(t, tr_idx[b])
    return out

def folds(groups, seed, k=5):
    ug = pd.unique(groups); rng = np.random.RandomState(seed); rng.shuffle(ug)
    fid = {g: i % k for i, g in enumerate(ug)}
    return np.array([fid[g] for g in groups])

def metrics(yt, yp):
    ape = np.abs(np.exp(yp) - np.exp(yt)) / np.exp(yt)
    return dict(medAPE=np.median(ape), within20=(ape <= .2).mean(), within10=(ape <= .1).mean(), R2=1 - ((yt - yp) ** 2).sum() / ((yt - yt.mean()) ** 2).sum(), bias=np.median(yp - yt))

def run(model, cols, tr, te, seed, quant=None):
    t_oof = te_oof(tr, seed); t_full = te_fit(tr)
    Xtr = X.iloc[tr][cols].copy(); Xte = X.iloc[te][cols].copy()
    if model != "base":
        for j, n in enumerate(["te_prov", "te_dist", "te_ward"]):
            Xtr[n] = t_oof[:, j]; Xte[n] = te_apply(t_full, te)[:, j]
    if model == "base":   # median-of-district price per m2 x area
        pred = te_apply(t_full, te)[:, 1] + np.log(df.land_area_m2.values[te]); return pred
    if model == "ridge":
        med = Xtr.median(); Xtr = Xtr.fillna(med); Xte = Xte.fillna(med)
        for c in CATS: pass
        cat_oh = pd.get_dummies(pd.concat([Xtr, Xte])[[c for c in CATS if c in cols]].astype(str), dtype=float)
        numc = [c for c in Xtr.columns if c not in CATS]
        mu, sd = Xtr[numc].mean(), Xtr[numc].std().replace(0, 1)
        A = np.c_[((Xtr[numc] - mu) / sd).values, cat_oh.iloc[:len(Xtr)].values]; B = np.c_[((Xte[numc] - mu) / sd).values, cat_oh.iloc[len(Xtr):].values]
        m = Ridge(alpha=10.0).fit(A, y[tr]); return m.predict(B)
    catf = [c for c in CATS if c in cols]
    kw = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=seed,
              categorical_features=[Xtr.columns.get_loc(c) for c in catf])
    if quant: return HistGradientBoostingRegressor(loss="quantile", quantile=quant, **kw).fit(Xtr, y[tr]).predict(Xte)
    return HistGradientBoostingRegressor(**kw).fit(Xtr, y[tr]).predict(Xte)

SEEDS = [0, 1, 2]
CONFIGS = {
    "B0 district median price/m² × area": ("base", FEAT_BASE),
    "R  Ridge (+ location TE)": ("ridge", FEAT_BASE),
    "G0 GBM without location TE (province only)": ("gbm_noTE", [c for c in FEAT_BASE]),
    "G1 GBM + location TE": ("gbm", FEAT_BASE),
    "G2 G1 without text flags (txt_*)": ("gbm", [c for c in FEAT_BASE if c not in TXTCOLS]),
}
rows = []; preds = {}
for name, (model, cols) in CONFIGS.items():
    for s in SEEDS:
        fid = folds(df.house_group_id.values, s)
        pr = np.zeros(len(df))
        for f in range(5):
            te = np.where(fid == f)[0]; tr = np.where(fid != f)[0]
            if model == "gbm_noTE":
                Xtr = X.iloc[tr][cols]; Xte = X.iloc[te][cols]; catf = [c for c in CATS if c in cols]
                m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, random_state=s,
                                                  categorical_features=[Xtr.columns.get_loc(c) for c in catf]).fit(Xtr, y[tr]); pr[te] = m.predict(Xte)
            else:
                pr[te] = run(model, cols, tr, te, s)
        r = metrics(y, pr); r.update(model=name, seed=s); rows.append(r); preds[(name, s)] = pr
res = pd.DataFrame(rows)
summ = res.groupby("model", sort=False)[["medAPE", "within20", "within10", "R2", "bias"]].agg(["mean", "std"]).round(4)
print("\n=== GroupKFold(5) by house_group_id, 3 seeds (pooled out-of-fold) ==="); print(summ.to_string())
res.to_csv(os.path.join(ROOT, "data", "processed", "qc", "model_check_results.csv"), index=False)

best = "G1 GBM + location TE"; pb = np.mean([preds[(best, s)] for s in SEEDS], axis=0)
ape = np.abs(np.exp(pb) - np.exp(y)) / np.exp(y)
d2 = df.assign(ape=ape, err=pb - y)
print("\n=== Error by segment (G1, mean of 3 seeds) ===")
def seg(col, bins=None, labels=None):
    k = pd.cut(d2[col], bins, labels=labels) if bins is not None else d2[col]
    return d2.groupby(k).agg(n=("ape", "size"), medAPE=("ape", "median"), within20=("ape", lambda s: (s <= .2).mean()), bias=("err", "median")).round(3)
print(seg("source")); d2["prov_grp"] = np.where(d2.province.eq("Hồ Chí Minh"), "HCM", np.where(d2.province.eq("Hà Nội"), "Hà Nội", "other provinces")); print(seg("prov_grp"))
d2["price_ty"] = df.price_vnd / 1e9; print(seg("price_ty", [0, 2, 4, 6, 10, 20, 1000], ["<2", "2-4", "4-6", "6-10", "10-20", ">20"]))
print(seg("property_type").sort_values("n", ascending=False).head(6))

# --- noise floor: same house, different posting/source
g = df.assign(lp=y).groupby("house_group_id")
sz = g.size(); multi = df[df.house_group_id.isin(sz[sz > 1].index)].assign(lp=y[df.house_group_id.isin(sz[sz > 1].index)])
def spread(sub):
    gg = sub.groupby("house_group_id").lp.agg(lambda s: s.max() - s.min()); return gg
cross = multi.groupby("house_group_id").source.nunique(); cs = spread(multi[multi.house_group_id.isin(cross[cross > 1].index)])
print(f"\n=== Noise ceiling: one house, several listings ===\ngroups with ≥2 listings: {len(sz[sz>1])}; same house across sources: {len(cs)}; median log-price spread inside a group = {spread(multi).median():.3f} (≈{(np.exp(spread(multi).median())-1)*100:.1f} %), khác nguồn = {cs.median():.3f}")

# --- leakage / sanity checks
sh = []
fid = folds(df.house_group_id.values, 0); pr = np.zeros(len(df)); yy = np.random.RandomState(0).permutation(y)
for f in range(5):
    te = np.where(fid == f)[0]; tr = np.where(fid != f)[0]; m = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(X.iloc[tr][FEAT_BASE], yy[tr]); pr[te] = m.predict(X.iloc[te][FEAT_BASE])
print("\n=== Sanity checks ===\nshuffled labels → R² log:", round(metrics(yy, pr)["R2"], 3), "(must be ≈ 0)")
kf = KFold(5, shuffle=True, random_state=0); pr = np.zeros(len(df))
for tr, te in kf.split(df):
    pr[te] = run("gbm", FEAT_BASE, tr, te, 0)
print("random split by listing (NOT by group):", {k: round(v, 4) for k, v in metrics(y, pr).items()}, "← compare with GroupKFold to see the leakage through re-posted houses")

# --- learning curve
print("\n=== Learning curve (G1): error with 25/50/75/100 % of the training data ===")
fid = folds(df.house_group_id.values, 0); lc = {}
for frac in [0.25, 0.5, 0.75, 1.0]:
    pr = np.zeros(len(df)); rng = np.random.RandomState(1)
    for f in range(5):
        te = np.where(fid == f)[0]; tr = np.where(fid != f)[0]
        if frac < 1: tr = rng.choice(tr, int(len(tr) * frac), replace=False)
        pr[te] = run("gbm", FEAT_BASE, tr, te, 0)
    lc[frac] = metrics(y, pr)
print(pd.DataFrame(lc).T.round(4).to_string())

# --- interval calibration
fid = folds(df.house_group_id.values, 0); lo = np.zeros(len(df)); hi = np.zeros(len(df))
for f in range(5):
    te = np.where(fid == f)[0]; tr = np.where(fid != f)[0]
    lo[te] = run("gbm", FEAT_BASE, tr, te, 0, quant=0.1); hi[te] = run("gbm", FEAT_BASE, tr, te, 0, quant=0.9)
cov = ((y >= lo) & (y <= hi)).mean(); wid = np.median(np.exp(hi - lo))
print(f"\n=== 80 % prediction interval (quantiles 10–90): actual coverage {cov:.3f} (target 0.80); median width = ×{wid:.2f} (upper / lower)")
