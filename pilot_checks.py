"""Sanity checks on the pilot baselines: fold spread, duplicates, Ridge blow-up, chart bins."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from xgboost import XGBRegressor

from pilot_analysis import NUM, SEED, TEXT_FLAGS, fold_design, load_clean, metrics, profile

raw, df = load_clean()
clean, _ = profile(raw, df)
clean = clean.reset_index(drop=True)
y_bn = clean["price_vnd"].to_numpy() / 1e9


def xgb():
    return XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                        colsample_bytree=0.8, random_state=SEED, n_jobs=-1)


def run(splits, numeric):
    scores, pred = [], np.zeros(len(clean))
    for train_idx, test_idx in splits:
        x_train, x_test = fold_design(clean.iloc[train_idx], clean.iloc[test_idx], numeric, None)
        pred[test_idx] = np.exp(xgb().fit(x_train, np.log(y_bn[train_idx])).predict(x_test))
        scores.append(metrics(y_bn[test_idx], pred[test_idx]))
    return pd.DataFrame(scores), metrics(y_bn, pred)


# Same price, area and district is treated as a likely re-post of one property.
dup_key = clean["price_vnd"].astype(str) + "|" + clean["area_m2"].astype(str) + "|" + clean["district"].astype(str)
print("likely duplicate rows beyond first:", int(dup_key.duplicated().sum()), "of", len(clean))
print("rows in a duplicate group:", int(dup_key.duplicated(keep=False).sum()))

random_folds = list(KFold(5, shuffle=True, random_state=SEED).split(clean))
group_folds = list(GroupKFold(5).split(clean, groups=dup_key))
for name, splits, numeric in [("random/tabular", random_folds, NUM),
                              ("random/tabular+flags", random_folds, NUM + list(TEXT_FLAGS)),
                              ("grouped/tabular", group_folds, NUM)]:
    folds, overall = run(splits, numeric)
    print(name, {k: round(v, 3) for k, v in overall.items()},
          "fold r2 sd", round(folds["r2_log"].std(), 3), "fold medape sd", round(folds["medape"].std(), 3))

ridge_pred = np.zeros(len(clean))
for train_idx, test_idx in random_folds:
    x_train, x_test = fold_design(clean.iloc[train_idx], clean.iloc[test_idx], NUM, None)
    ridge_pred[test_idx] = np.exp(Ridge(alpha=3.0).fit(x_train, np.log(y_bn[train_idx])).predict(x_test))
worst = np.argsort(-np.abs(ridge_pred - y_bn))[:3]
print("ridge worst:", clean.iloc[worst][["area_m2", "floors", "street_width_m"]].to_dict("records"),
      ridge_pred[worst].round(0).tolist(), y_bn[worst].round(1).tolist())
abs_err = np.sort(np.abs(ridge_pred - y_bn))
print("ridge MAE without 5 worst:", round(abs_err[:-5].mean(), 2))

print("area describe", clean["area_m2"].describe().round(1).to_dict())
print("floors max", clean["floors"].max(), "street max", clean["street_width_m"].max())
missing_bed = df[df["bedrooms"].isna()]
print("missing-bedroom rows:", len(missing_bed))
print(missing_bed["text"].str[:90].head(4).tolist())
print("floors recoverable regex check", missing_bed["text"].str.contains(r"phòng|pn|\bp\b", regex=True).mean())

price = clean["price_vnd"] / 1e9
edges = np.arange(0, 105, 5)
print("hist_raw (5bn bins, last = 100+):", np.histogram(price.clip(upper=99.9), bins=edges)[0].tolist())
log_edges = np.arange(0, 2.81, 0.2)
print("hist_log10 (0.2 bins):", np.histogram(np.log10(price), bins=log_edges)[0].tolist(),
      "min/max log10", round(np.log10(price).min(), 2), round(np.log10(price).max(), 2))
groups = clean.groupby("province")
table = pd.DataFrame({"n": groups.size(), "median_bn": (groups["price_vnd"].median() / 1e9).round(1),
                      "ppm2_median_m": groups["price_per_m2_m"].median().round(0)})
print(table[table["n"] >= 30].sort_values("median_bn", ascending=False).to_string())
print(json.dumps({"corr_log_area": round(float(np.corrcoef(np.log(clean["area_m2"]), np.log(clean["price_vnd"]))[0, 1]), 3)}))
