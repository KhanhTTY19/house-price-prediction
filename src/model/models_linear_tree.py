"""Linear and single-tree learners (lecture L7): OLS, Ridge, a decision tree and a random forest. Used through
models.py."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

NAMES = ["ols", "ridge", "dtree", "rf"]


def fit(lib, params, Xtr, ytr, cat_idx, seed, threads):
    """Fitted estimator for one of NAMES. Linear models get median imputation + scaling + one-hot categoricals;
    the trees get median imputation (scikit-learn 1.3 trees do not accept NaN) and the integer category codes."""
    if lib in ("ridge", "ols"):
        num_idx = [i for i in range(Xtr.shape[1]) if i not in cat_idx]
        pre = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_idx),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_idx),
        ])
        est = Ridge(alpha=params.get("alpha", 10.0)) if lib == "ridge" else LinearRegression()
        m = Pipeline([("pre", pre), ("est", est)])
    else:
        est = DecisionTreeRegressor(random_state=seed, **params) if lib == "dtree" else RandomForestRegressor(random_state=seed, n_jobs=threads, **params)
        m = Pipeline([("imp", SimpleImputer(strategy="median")), ("est", est)])
    m.fit(Xtr, ytr)
    return m
