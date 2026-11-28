"""Model factory: baseline-free wrappers around Ridge, HistGradientBoosting, LightGBM, XGBoost, CatBoost.

fit_predict(name, params, Xtr, ytr, Xap, cat_idx, ...) hides the library differences (categorical handling,
thread count, sample weights, quantile loss) so the comparison script treats every model the same way.
"""
import math
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

# random-search spaces (small on purpose: 12 draws per model is the budget)
SPACES = {
    "ridge": dict(alpha=[1.0, 3.0, 10.0, 30.0, 100.0]),
    "hgb": dict(learning_rate=[0.03, 0.05, 0.1], max_leaf_nodes=[15, 31, 63], min_samples_leaf=[10, 20, 50],
                l2_regularization=[0.0, 1.0, 3.0], max_iter=[300, 600]),
    "lgbm": dict(learning_rate=[0.03, 0.05, 0.1], num_leaves=[15, 31, 63], min_child_samples=[10, 20, 50],
                 reg_lambda=[0.0, 1.0, 3.0], colsample_bytree=[0.7, 0.9], subsample=[0.8, 1.0], subsample_freq=[1],
                 n_estimators=[300, 600]),
    "xgb": dict(learning_rate=[0.03, 0.05, 0.1], max_depth=[4, 6, 8], min_child_weight=[1, 5, 10],
                reg_lambda=[1.0, 3.0, 10.0], subsample=[0.8, 1.0], colsample_bytree=[0.7, 0.9], n_estimators=[300, 600]),
    "cat": dict(depth=[4, 6, 8], learning_rate=[0.03, 0.05, 0.1], l2_leaf_reg=[1.0, 3.0, 10.0], iterations=[1000]),
}
SPACES["cat_te"] = SPACES["cat"]
# wider spaces for the second tuning round (the first search picked the largest tree count / smallest rate offered)
SPACES["xgb_wide"] = dict(learning_rate=[0.01, 0.02, 0.03], max_depth=[6, 8, 10], min_child_weight=[5, 10, 20],
                          reg_lambda=[1.0, 3.0, 10.0], subsample=[0.7, 0.8], colsample_bytree=[0.5, 0.7, 0.9],
                          n_estimators=[1000, 1500, 2500], gamma=[0.0, 0.05])
SPACES["cat_te_wide"] = dict(depth=[6, 8, 10], learning_rate=[0.03, 0.05, 0.1], l2_leaf_reg=[1.0, 3.0, 10.0],
                             iterations=[1500, 3000], random_strength=[0.5, 1.0, 2.0])
SPACES["hgb_wide"] = dict(learning_rate=[0.01, 0.02, 0.03], max_leaf_nodes=[31, 63, 127], min_samples_leaf=[10, 20, 40],
                          l2_regularization=[1.0, 3.0, 10.0], max_iter=[1000, 2000])

# the hand-set parameters of readiness_check.py (used as the "no tuning" reference)
DEFAULTS = {
    "ridge": dict(alpha=10.0),
    "hgb": dict(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, max_iter=400),
    "lgbm": dict(learning_rate=0.05, num_leaves=31, min_child_samples=20, reg_lambda=1.0, n_estimators=400),
    "xgb": dict(learning_rate=0.05, max_depth=6, min_child_weight=5, reg_lambda=1.0, n_estimators=400),
    "cat": dict(depth=6, learning_rate=0.05, l2_leaf_reg=3.0, iterations=1000),
    "cat_te": dict(depth=6, learning_rate=0.05, l2_leaf_reg=3.0, iterations=1000),
}


def available():
    out = ["base", "ridge", "hgb"]
    for lib, names in [("lightgbm", ["lgbm"]), ("xgboost", ["xgb"]), ("catboost", ["cat", "cat_te"])]:
        try:
            __import__(lib)
            out += names
        except ImportError:
            pass
    return out


def sample_configs(name, n_iter, seed=0):
    space = SPACES[name]
    total = math.prod(len(v) for v in space.values())
    return [dict(p) for p in ParameterSampler(space, n_iter=min(n_iter, total), random_state=seed)]


def _as_category(Xtr, Xap, cat_idx):
    """Shared category sets for train and apply frames (XGBoost works on the category codes, so the two
    frames must agree on them)."""
    Xtr, Xap = Xtr.copy(), Xap.copy()
    for i in cat_idx:
        c = Xtr.columns[i]
        a, b = Xtr[c], Xap[c]
        if a.dtype.kind in "iuf":
            # integer codes, -1 = missing -> nullable Int64 so the category index stays integer (XGBoost >= 3 rejects floats)
            a = pd.Series(a).astype("Int64").mask(pd.Series(a) < 0).values
            b = pd.Series(b).astype("Int64").mask(pd.Series(b) < 0).values
            cats = sorted({int(v) for v in pd.Series(a).dropna().unique()} | {int(v) for v in pd.Series(b).dropna().unique()})
        else:
            a, b = a.astype(str).values, b.astype(str).values
            cats = sorted(set(a) | set(b))
        Xtr[c] = pd.Categorical(a, categories=cats)
        Xap[c] = pd.Categorical(b, categories=cats)
    return Xtr, Xap


def _nan_negative(X, cat_idx):
    """LightGBM treats negative categorical codes as missing but warns on every fit; make it explicit."""
    X = X.copy()
    for i in cat_idx:
        c = X.columns[i]
        if X[c].dtype.kind in "iu":
            X[c] = X[c].astype(float).where(X[c] >= 0, np.nan)
    return X


def _cat_strings(X, cat_idx):
    X = X.copy()
    for i in cat_idx:
        c = X.columns[i]
        if X[c].dtype.kind in "iuf":
            X[c] = X[c].fillna(-1).astype(int)
        else:
            X[c] = X[c].astype(str)
    return X


def fit_predict(name, params, Xtr, ytr, Xap, cat_idx, seed=0, threads=4, sample_weight=None, quantile=None,
                return_model=False):
    """Fit one model on (Xtr, ytr) and predict Xap. `quantile` switches to pinball loss at that level."""
    lib = name.split("_")[0]
    params = dict(params or {})
    with threadpool_limits(limits=threads):
        if lib == "ridge":
            num_idx = [i for i in range(Xtr.shape[1]) if i not in cat_idx]
            pre = ColumnTransformer([
                ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_idx),
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_idx),
            ])
            m = Pipeline([("pre", pre), ("ridge", Ridge(alpha=params.get("alpha", 10.0)))])
            m.fit(Xtr, ytr, ridge__sample_weight=sample_weight)
        elif lib == "hgb":
            kw = dict(early_stopping=False, random_state=seed, categorical_features=cat_idx or None)
            if quantile:
                kw.update(loss="quantile", quantile=quantile)
            m = HistGradientBoostingRegressor(**kw, **params)
            m.fit(Xtr, ytr, sample_weight=sample_weight)
        elif lib == "lgbm":
            import lightgbm as lgb
            obj = dict(objective="quantile", alpha=quantile) if quantile else {}
            Xtr, Xap = _nan_negative(Xtr, cat_idx), _nan_negative(Xap, cat_idx)
            m = lgb.LGBMRegressor(n_jobs=threads, random_state=seed, verbose=-1, **obj, **params)
            m.fit(Xtr, ytr, sample_weight=sample_weight, categorical_feature=cat_idx or "auto")
        elif lib == "xgb":
            import xgboost as xgb
            Xtr, Xap = _as_category(Xtr, Xap, cat_idx)
            obj = dict(objective="reg:quantileerror", quantile_alpha=quantile) if quantile else {}
            m = xgb.XGBRegressor(n_jobs=threads, random_state=seed, tree_method="hist", enable_categorical=True,
                                 max_cat_to_onehot=1, **obj, **params)
            m.fit(Xtr, ytr, sample_weight=sample_weight)
        elif lib == "cat":
            from catboost import CatBoostRegressor
            Xtr, Xap = _cat_strings(Xtr, cat_idx), _cat_strings(Xap, cat_idx)
            loss = f"Quantile:alpha={quantile}" if quantile else "RMSE"
            m = CatBoostRegressor(thread_count=threads, random_seed=seed, verbose=0, loss_function=loss,
                                  cat_features=cat_idx, allow_writing_files=False, **params)
            m.fit(Xtr, ytr, sample_weight=sample_weight)
        else:
            raise ValueError(name)
        pred = np.asarray(m.predict(Xap), dtype=float)
    return (pred, m) if return_model else pred
