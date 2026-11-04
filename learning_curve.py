"""How much does more Chợ Tốt data help? Fixed grouped test set, growing training set, XGBoost on log price."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

NUM = ["log_area", "bedrooms", "floors", "toilets", "width_m", "length_m"]
CAT = ["province", "district", "direction", "house_type_code", "legal_code"]
SIZES = [500, 1000, 2000, 4000, 7500]

df = pd.read_csv("data/chotot_alonhadat_merged.csv")
df = df[df["source"] == "chotot"].reset_index(drop=True)
df["log_area"] = np.log(df["area_m2"])
for column in CAT:
    df[column] = df[column].astype("object").where(df[column].notna(), "missing").astype(str)
y = np.log(df["price_vnd"].to_numpy())

rows = []
for seed in range(3):
    train_idx, test_idx = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(df, groups=df["property_key"]))
    train_idx = np.random.RandomState(seed).permutation(train_idx)
    test = df.iloc[test_idx]
    hcm = (test["province"] == "Hồ Chí Minh").to_numpy()
    for size in SIZES:
        subset = train_idx[:size]
        pre = ColumnTransformer([("num", SimpleImputer(strategy="median"), NUM),
                                 ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CAT)])
        model = make_pipeline(pre, XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                                                colsample_bytree=0.8, random_state=seed, n_jobs=-1))
        pred = model.fit(df.iloc[subset], y[subset]).predict(test)
        ape = np.abs(np.exp(pred) - np.exp(y[test_idx])) / np.exp(y[test_idx])
        rows.append({"size": len(subset), "r2_log": r2_score(y[test_idx], pred), "medape": np.median(ape),
                     "medape_hcm": np.median(ape[hcm]), "medape_other": np.median(ape[~hcm])})
result = pd.DataFrame(rows).groupby("size").agg(["mean", "std"]).round(3)
print(result.to_string())
result.to_csv("data/learning_curve.csv")
