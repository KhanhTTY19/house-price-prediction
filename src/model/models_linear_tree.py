"""Linear and single-tree learners (the models covered in lecture L7): OLS, Ridge, LASSO, a decision tree and a
random forest, with their random-search spaces and hand-set defaults. Used through models.py."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

NAMES = ["ols", "ridge", "lasso", "dtree", "rf"]
SPACES = {
    "ridge": dict(alpha=[1.0, 3.0, 10.0, 30.0, 100.0]),
    "ols": dict(fit_intercept=[True]),
    "lasso": dict(alpha=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2]),
    "dtree": dict(max_depth=[6, 8, 12, 16, None], min_samples_leaf=[5, 10, 20, 50]),
    "rf": dict(n_estimators=[300, 500], max_features=[0.3, 0.5, 0.8], min_samples_leaf=[1, 3, 5, 10], max_depth=[None, 20]),
}
DEFAULTS = {
    "ridge": dict(alpha=10.0), "ols": dict(), "lasso": dict(alpha=1e-3),
    "dtree": dict(max_depth=12, min_samples_leaf=20), "rf": dict(n_estimators=300, max_features=0.5, min_samples_leaf=3),
}


def fit(lib, params, Xtr, ytr, cat_idx, seed, threads, sample_weight):
    """Fitted estimator for one of NAMES. Linear models get median imputation + scaling + one-hot categoricals;
    the trees get median imputation (scikit-learn 1.3 trees do not accept NaN) and the integer category codes."""
    if lib in ("ridge", "ols", "lasso"):
        num_idx = [i for i in range(Xtr.shape[1]) if i not in cat_idx]
        pre = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_idx),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_idx),
        ])
        est = {"ridge": lambda: Ridge(alpha=params.get("alpha", 10.0)),
               "ols": lambda: LinearRegression(),
               "lasso": lambda: Lasso(alpha=params.get("alpha", 1e-3), max_iter=5000)}[lib]()
        m = Pipeline([("pre", pre), ("est", est)])
    else:
        est = DecisionTreeRegressor(random_state=seed, **params) if lib == "dtree" else RandomForestRegressor(random_state=seed, n_jobs=threads, **params)
        m = Pipeline([("imp", SimpleImputer(strategy="median")), ("est", est)])
    m.fit(Xtr, ytr, est__sample_weight=sample_weight)
    return m
