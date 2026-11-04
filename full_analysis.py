"""EDA and baselines on the merged two-source table, 5-fold CV grouped by likely re-posts.

Common fields exist in both sources. Source-specific fields are blank for the other source:
XGBoost reads the blanks as missing, the other models get median-imputed values plus indicators.
Writes aggregates only (data/full_results.json); the merged table itself must not be published.
Usage: python full_analysis.py
"""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from pilot_analysis import PRICE_IN_TEXT, TEXT_FLAGS, norm

SEED = 42
COMMON_NUM = ["log_area", "bedrooms", "floors"]
COMMON_CAT = ["province", "district", "direction", "source"]
SPECIFIC_NUM = ["toilets", "width_m", "length_m", "street_width_m", "parking"]
SPECIFIC_CAT = ["house_type_code", "legal_code"]
FLAGS = list(TEXT_FLAGS)
FILLED = ["floors", "width_m", "length_m"]
FROM_TEXT = [f"{column}_from_text" for column in FILLED]


def raw(columns):
    return [f"{c}_raw" if c in FILLED else c for c in columns]
BIG_PROVINCES = ["Hà Nội", "Bình Dương", "Đà Nẵng", "Đồng Nai"]


def load():
    df = pd.read_csv("data/chotot_alonhadat_clean.csv", dtype={"listing_id": str})
    df["log_area"] = np.log(df["area_m2"])
    for column in COMMON_CAT + SPECIFIC_CAT:
        df[column] = df[column].astype("object").where(df[column].notna(), "missing").astype(str)
    # *_raw columns undo the text-based filling, so both versions can be compared on the same folds.
    for column in FILLED:
        df[f"{column}_raw"] = df[column].where(df[f"{column}_from_text"] == 0)
    masked = df["text_model"].fillna("").map(norm)
    for name, pattern in TEXT_FLAGS.items():
        df[name] = masked.str.contains(pattern, regex=True).astype(int)
    df["tier"] = np.where(df["province"] == "Hồ Chí Minh", "TP.HCM",
                          np.where(df["province"].isin(BIG_PROVINCES), "4 tỉnh lớn", "Tỉnh khác"))
    return df.reset_index(drop=True)


def preprocessor(numeric, categorical, for_trees):
    num = SimpleImputer(strategy="median", add_indicator=True)
    if not for_trees:
        num = make_pipeline(num, StandardScaler())
    cat = OneHotEncoder(handle_unknown="ignore", min_frequency=10)
    return ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)], sparse_threshold=1.0)


def xgb_preprocessor(numeric, categorical):
    cat = OneHotEncoder(handle_unknown="ignore", min_frequency=10)
    return ColumnTransformer([("num", "passthrough", numeric), ("cat", cat, categorical)], sparse_threshold=1.0)


def models(numeric, categorical):
    return {
        "Ridge": lambda: make_pipeline(preprocessor(numeric, categorical, False), Ridge(alpha=3.0)),
        "Random forest": lambda: make_pipeline(preprocessor(numeric, categorical, True),
                                               RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                                                     n_jobs=-1, random_state=SEED)),
        "XGBoost": lambda: make_pipeline(xgb_preprocessor(numeric, categorical),
                                         XGBRegressor(n_estimators=600, max_depth=6, learning_rate=0.05,
                                                      subsample=0.8, colsample_bytree=0.8,
                                                      random_state=SEED, n_jobs=-1)),
    }


def scores(y_vnd, pred_vnd):
    y_bn, pred_bn = y_vnd / 1e9, pred_vnd / 1e9
    return {
        "mae_bn": float(mean_absolute_error(y_bn, pred_bn)),
        "rmse_bn": float(np.sqrt(mean_squared_error(y_bn, pred_bn))),
        "medape": float(np.median(np.abs(pred_bn - y_bn) / y_bn)),
        "r2_log": float(r2_score(np.log(y_bn), np.log(pred_bn))),
        "n": int(len(y_bn)),
    }


def eda(df):
    price_bn = df["price_vnd"] / 1e9
    log10 = np.log10(price_bn)
    edges = np.arange(np.floor(log10.min() * 5) / 5, log10.max() + 0.2, 0.2)
    grouped = df.groupby("province")
    table = pd.DataFrame({"n": grouped.size(), "median_bn": grouped["price_vnd"].median() / 1e9,
                          "ppm2_m": (grouped["price_vnd"].median() / grouped["area_m2"].median()) / 1e6})
    return {
        "n": int(len(df)), "by_source": df["source"].value_counts().to_dict(),
        "mean_bn": round(float(price_bn.mean()), 2), "median_bn": round(float(price_bn.median()), 2),
        "skew": round(float(price_bn.skew()), 2), "log_skew": round(float(np.log(price_bn).skew()), 2),
        "corr_log_area_log_price": round(float(np.corrcoef(df["log_area"], np.log(df["price_vnd"]))[0, 1]), 3),
        "hist_bn_5": np.histogram(price_bn.clip(upper=49.99), bins=np.arange(0, 52.5, 2.5))[0].tolist(),
        "hist_log10": {"edges": edges.round(2).tolist(), "counts": np.histogram(log10, bins=edges)[0].tolist()},
        "median_bn_by_source": (df.groupby("source")["price_vnd"].median() / 1e9).round(2).to_dict(),
        "provinces": table.sort_values("n", ascending=False).head(8).round(1).to_dict("index"),
        "tier_counts": df["tier"].value_counts().to_dict(),
        "missing_by_source": df.groupby("source")[["bedrooms", "floors", "direction", "toilets", "width_m",
                                                  "length_m", "street_width_m", "legal_code"]]
                               .agg(lambda s: round(float((s.isna() | (s == "missing")).mean()), 3)).to_dict("index"),
    }


def main():
    df = load()
    y = df["price_vnd"].to_numpy(dtype=float)
    folds = list(GroupKFold(5).split(df, groups=df["property_key"]))
    setups = {
        "Trường chung": (raw(COMMON_NUM), COMMON_CAT),
        "Chung + riêng": (raw(COMMON_NUM + SPECIFIC_NUM), COMMON_CAT + SPECIFIC_CAT),
        "Chung + riêng + cờ văn bản": (raw(COMMON_NUM + SPECIFIC_NUM) + FLAGS, COMMON_CAT + SPECIFIC_CAT),
        "Bù từ văn bản": (COMMON_NUM + SPECIFIC_NUM + FROM_TEXT, COMMON_CAT + SPECIFIC_CAT),
        "Bù từ văn bản + cờ văn bản": (COMMON_NUM + SPECIFIC_NUM + FROM_TEXT + FLAGS, COMMON_CAT + SPECIFIC_CAT),
    }

    results, oof, fold_scores = [], {}, {}
    median_pred = np.zeros(len(df))
    for train_idx, test_idx in folds:
        median_pred[test_idx] = np.median(y[train_idx])
    results.append({"model": "Trung vị", "setup": "-", **scores(y, median_pred)})
    for setup_name, (numeric, categorical) in setups.items():
        for model_name, make_model in models(numeric, categorical).items():
            if model_name != "XGBoost" and setup_name != "Chung + riêng":
                continue
            pred = np.zeros(len(df))
            per_fold = []
            for train_idx, test_idx in folds:
                fitted = make_model().fit(df.iloc[train_idx], np.log(y[train_idx]))
                pred[test_idx] = np.exp(fitted.predict(df.iloc[test_idx]))
                per_fold.append(scores(y[test_idx], pred[test_idx]))
            fold_scores[(model_name, setup_name)] = per_fold
            results.append({"model": model_name, "setup": setup_name, **scores(y, pred),
                            "fold_medape_sd": float(np.std([s["medape"] for s in per_fold], ddof=1)),
                            "fold_r2_sd": float(np.std([s["r2_log"] for s in per_fold], ddof=1))})
            oof[(model_name, setup_name)] = pred
            print(results[-1], flush=True)

    # Same folds for every setup, so a gain counts only if it holds fold by fold.
    base = fold_scores[("XGBoost", "Chung + riêng")]
    paired = {}
    for setup_name in ["Chung + riêng + cờ văn bản", "Bù từ văn bản", "Bù từ văn bản + cờ văn bản"]:
        diffs = [b["medape"] - o["medape"] for b, o in zip(base, fold_scores[("XGBoost", setup_name)])]
        paired[setup_name] = {"medape_gain_points_by_fold": [round(100 * d, 2) for d in diffs],
                              "folds_improved": int(sum(d > 0 for d in diffs))}
    print("paired vs 'Chung + riêng':", json.dumps(paired, ensure_ascii=False), flush=True)

    best = oof[("XGBoost", "Bù từ văn bản + cờ văn bản")]
    by_group = {f"{kind}:{name}": scores(y[mask], best[mask])
                for kind, column in [("tier", "tier"), ("source", "source")]
                for name in df[column].unique() for mask in [(df[column] == name).to_numpy()]}

    truth, direct, via_reg = (np.empty(len(df), int) for _ in range(3))
    numeric, categorical = setups["Bù từ văn bản + cờ văn bản"]
    for train_idx, test_idx in folds:
        cuts = np.quantile(y[train_idx], [1 / 3, 2 / 3])
        truth[test_idx] = np.digitize(y[test_idx], cuts)
        classifier = make_pipeline(preprocessor(numeric, categorical, True),
                                   RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                                                          class_weight="balanced", random_state=SEED))
        direct[test_idx] = classifier.fit(df.iloc[train_idx], np.digitize(y[train_idx], cuts)).predict(df.iloc[test_idx])
        via_reg[test_idx] = np.digitize(best[test_idx], cuts)
    classification = {name: {"accuracy": float(accuracy_score(truth, pred)),
                             "macro_f1": float(f1_score(truth, pred, average="macro")),
                             "confusion": confusion_matrix(truth, pred).tolist()}
                      for name, pred in [("Luôn đoán lớp giữa", np.ones(len(df), int)),
                                         ("Random forest phân loại", direct),
                                         ("XGBoost hồi quy rồi chia ngưỡng", via_reg)]}

    out = {"eda": eda(df), "regression": results, "paired": paired, "by_group": by_group,
           "classification": classification,
           "tercile_cuts_bn": (np.quantile(y, [1 / 3, 2 / 3]) / 1e9).round(2).tolist()}
    with open("data/full_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ["eda", "by_group", "classification", "tercile_cuts_bn"]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
