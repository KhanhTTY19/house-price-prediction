"""Clean the pilot crawl, profile it, and run first baselines with 5-fold CV.

Numbers from this script describe a 600-listing pilot, not the final dataset.
Usage: python pilot_analysis.py
"""
import json
import re
import unicodedata

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

SEED = 42
BILLION = 1e9
NUM = ["area_m2", "bedrooms", "floors", "street_width_m", "parking"]
CAT = ["province", "district", "direction"]
TEXT_FLAGS = {
    "txt_hxh": r"hẻm xe hơi|hxh|ô ?tô|oto|xe hơi",
    "txt_mat_tien": r"mặt tiền|mặt phố|mặt đường|\bmt\b",
    "txt_kinh_doanh": r"kinh doanh",
    "txt_so_do": r"sổ đỏ|sổ hồng|\bshr\b|sổ riêng",
    "txt_noi_that": r"nội thất",
    "txt_gap": r"bán gấp|gấp|cắt lỗ|giảm",
}
PRICE_IN_TEXT = r"\d+[.,]?\d*\s*(?:tỷ|tỉ|ty|triệu|tr)\b"


def to_float(text):
    match = re.search(r"\d+(?:[.,]\d+)?", str(text))
    return float(match.group().replace(",", ".")) if match else np.nan


def district_of(old_address):
    match = re.search(r"((?:Quận|Huyện|Thị xã|Thành phố|TP\.?)\s[^,]+),\s*[^,]+$", str(old_address))
    return match.group(1).strip() if match else np.nan


def norm(text):
    return unicodedata.normalize("NFC", str(text)).lower()


def load_clean():
    raw = pd.read_csv("data/alonhadat_pilot.csv", dtype={"listing_id": str})
    df = raw.copy()
    df["price_vnd"] = pd.to_numeric(df["price_vnd"], errors="coerce")
    df["area_m2"] = df["area_m2"].astype(str).str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    df["area_m2"] = pd.to_numeric(df["area_m2"], errors="coerce")
    df["bedrooms"] = pd.to_numeric(df["bedrooms"], errors="coerce")
    df["floors"] = df["floors"].map(to_float)
    df["street_width_m"] = df["street_width_text"].map(to_float)
    df["district"] = df["old_address"].map(district_of)
    df["direction"] = df["direction"].replace("", np.nan)
    df["text"] = (df["title"].fillna("") + " . " + df["description_brief"].fillna("")).map(norm)
    df["text_masked"] = df["text"].str.replace(PRICE_IN_TEXT, " ", regex=True)
    for name, pattern in TEXT_FLAGS.items():
        df[name] = df["text_masked"].str.contains(pattern, regex=True).astype(int)
    return raw, df


def profile(raw, df):
    has_price = df["price_vnd"].notna() & (df["price_vnd"] > 0)
    missing = {c: float(df[c].isna().mean()) for c in
               ["price_vnd", "area_m2", "bedrooms", "floors", "street_width_m", "direction", "district"]}
    usable = df[has_price & df["area_m2"].notna() & (df["area_m2"] > 0)].copy()
    usable["price_per_m2_m"] = usable["price_vnd"] / usable["area_m2"] / 1e6
    low, high = usable["price_per_m2_m"].quantile([0.01, 0.99])
    clean = usable[usable["price_per_m2_m"].between(low, high)].copy()
    stats = {
        "n_raw": int(len(raw)),
        "n_fields_raw": int(raw.shape[1]),
        "n_usable": int(len(usable)),
        "n_clean": int(len(clean)),
        "missing": missing,
        "no_price_text_examples": df.loc[~has_price, "price_text"].value_counts().head(5).to_dict(),
        "date_min": str(df["date_posted"].min()),
        "date_max": str(df["date_posted"].max()),
        "n_provinces": int(clean["province"].nunique()),
        "n_districts": int(clean["district"].nunique()),
        "top_provinces": clean["province"].value_counts().head(6).to_dict(),
        "price_bn_quantiles": (clean["price_vnd"] / BILLION).quantile([.05, .25, .33, .5, .67, .75, .95]).round(2).to_dict(),
        "price_mean_bn": round(clean["price_vnd"].mean() / BILLION, 2),
        "price_skew": round(float(clean["price_vnd"].skew()), 2),
        "log_price_skew": round(float(np.log(clean["price_vnd"]).skew()), 2),
        "ppm2_median_m": round(float(clean["price_per_m2_m"].median()), 1),
        "ppm2_cut_low_high_m": [round(float(low), 1), round(float(high), 1)],
        "text_with_price_share": float(df["text"].str.contains(PRICE_IN_TEXT, regex=True).mean()),
        "text_bedroom_recoverable": float(
            df.loc[df["bedrooms"].isna(), "text"].str.contains(r"\d\s*(?:pn|phòng ngủ)", regex=True).mean()),
        "text_flag_rates": {k: float(clean[k].mean()) for k in TEXT_FLAGS},
        "address_new_differs_old_district": float(clean["old_address"].notna().mean()),
    }
    return clean, stats


def features(df, numeric, categorical):
    num_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    cat_pipe = make_pipeline(SimpleImputer(strategy="most_frequent"),
                             OneHotEncoder(handle_unknown="ignore", min_frequency=5))
    return ColumnTransformer([("num", num_pipe, numeric), ("cat", cat_pipe, categorical)], sparse_threshold=1.0)


def fold_design(train, test, numeric, text_col):
    pre = features(train, numeric, CAT)
    x_train, x_test = pre.fit_transform(train), pre.transform(test)
    if text_col:
        vectorizer = TfidfVectorizer(max_features=300, ngram_range=(1, 2), min_df=3)
        x_train = sparse.hstack([x_train, vectorizer.fit_transform(train[text_col])]).tocsr()
        x_test = sparse.hstack([x_test, vectorizer.transform(test[text_col])]).tocsr()
    return x_train, x_test


def regressors():
    return {
        "Ridge": lambda: Ridge(alpha=3.0),
        "Random Forest": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=SEED),
        "XGBoost": lambda: XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                                        colsample_bytree=0.8, random_state=SEED, n_jobs=-1),
    }


def metrics(y_bn, pred_bn):
    return {
        "mae_bn": mean_absolute_error(y_bn, pred_bn),
        "medape": float(np.median(np.abs(pred_bn - y_bn) / y_bn)),
        "r2_log": r2_score(np.log(y_bn), np.log(np.clip(pred_bn, 1e-3, None))),
    }


def evaluate(clean):
    flags = list(TEXT_FLAGS)
    setups = {
        "Bảng": (NUM, None),
        "Bảng + cờ từ văn bản": (NUM + flags, None),
        "Bảng + TF-IDF (đã che giá)": (NUM, "text_masked"),
        "Bảng + TF-IDF (chưa che giá)": (NUM, "text"),
    }
    clean = clean.reset_index(drop=True)
    y_bn = clean["price_vnd"].to_numpy() / BILLION
    folds = list(KFold(5, shuffle=True, random_state=SEED).split(clean))

    rows = []
    median_pred = np.zeros(len(clean))
    for train_idx, test_idx in folds:
        median_pred[test_idx] = np.median(y_bn[train_idx])
    rows.append({"model": "Trung vị (mốc so sánh)", "features": "-", **metrics(y_bn, median_pred)})

    oof = {}
    for model_name, make_model in regressors().items():
        for setup_name, (numeric, text_col) in setups.items():
            pred = np.zeros(len(clean))
            for train_idx, test_idx in folds:
                train, test = clean.iloc[train_idx], clean.iloc[test_idx]
                x_train, x_test = fold_design(train, test, numeric, text_col)
                model = make_model().fit(x_train, np.log(y_bn[train_idx]))
                pred[test_idx] = np.exp(model.predict(x_test))
            rows.append({"model": model_name, "features": setup_name, **metrics(y_bn, pred)})
            oof[(model_name, setup_name)] = pred
    regression = pd.DataFrame(rows)

    # Segment cut points come from each training fold only, so the test fold never shapes its own label.
    truth, direct, via_reg = np.empty(len(clean), int), np.empty(len(clean), int), np.empty(len(clean), int)
    reg_oof = oof[("XGBoost", "Bảng")]
    for train_idx, test_idx in folds:
        train, test = clean.iloc[train_idx], clean.iloc[test_idx]
        cuts = np.quantile(y_bn[train_idx], [1 / 3, 2 / 3])
        truth[test_idx] = np.digitize(y_bn[test_idx], cuts)
        x_train, x_test = fold_design(train, test, NUM, None)
        classifier = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                                            class_weight="balanced", random_state=SEED)
        direct[test_idx] = classifier.fit(x_train, np.digitize(y_bn[train_idx], cuts)).predict(x_test)
        via_reg[test_idx] = np.digitize(reg_oof[test_idx], cuts)
    baseline = np.ones(len(clean), int)
    classification = {
        name: {"accuracy": float(accuracy_score(truth, pred)),
               "macro_f1": float(f1_score(truth, pred, average="macro")),
               "confusion": confusion_matrix(truth, pred).tolist()}
        for name, pred in [("Luôn đoán lớp giữa", baseline), ("Random Forest phân loại trực tiếp", direct),
                           ("XGBoost hồi quy rồi chia ngưỡng", via_reg)]
    }
    cuts_all = np.quantile(y_bn, [1 / 3, 2 / 3]).round(2).tolist()
    return regression, classification, cuts_all


def main():
    raw, df = load_clean()
    clean, stats = profile(raw, df)
    regression, classification, cuts = evaluate(clean)
    stats["tercile_cuts_bn"] = cuts
    clean.drop(columns=["text", "text_masked"]).to_csv("data/alonhadat_pilot_clean.csv", index=False)
    regression.round(3).to_csv("data/pilot_regression_results.csv", index=False)
    with open("data/pilot_stats.json", "w", encoding="utf-8") as f:
        json.dump({"stats": stats, "classification": classification}, f, ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    print(regression.round(3).to_string())
    print(json.dumps(classification, ensure_ascii=False))
    print(df[["price_text", "area_m2", "bedrooms", "floors", "street_width_text", "district", "province"]].sample(6, random_state=1).to_string())


if __name__ == "__main__":
    main()
