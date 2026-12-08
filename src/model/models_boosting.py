"""Gradient boosting learners: XGBoost and CatBoost, and the library-specific handling of categorical columns. Used
through models.py. The final model is CatBoost with our target encoding (cat_te): the 8 integer-coded categorical
columns of features.CATS are passed as cat_features (CatBoost's ordered target statistics), the target-encoded
location columns are numeric. (LightGBM is used only for the transfer model, in tables/external_model.py.)"""
import pandas as pd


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


def _cat_strings(X, cat_idx):
    """CatBoost categorical columns: integer codes (missing = -1) or strings."""
    X = X.copy()
    for i in cat_idx:
        c = X.columns[i]
        if X[c].dtype.kind in "iuf":
            X[c] = X[c].fillna(-1).astype(int)
        else:
            X[c] = X[c].astype(str)
    return X


def fit(lib, params, Xtr, ytr, Xap, cat_idx, seed, threads):
    """Fitted estimator and the apply frame converted the way the library needs it."""
    if lib == "xgb":
        import xgboost as xgb
        Xtr, Xap = _as_category(Xtr, Xap, cat_idx)
        m = xgb.XGBRegressor(n_jobs=threads, random_state=seed, tree_method="hist", enable_categorical=True,
                             max_cat_to_onehot=1, **params)
        m.fit(Xtr, ytr)
    elif lib == "cat":
        from catboost import CatBoostRegressor
        Xtr, Xap = _cat_strings(Xtr, cat_idx), _cat_strings(Xap, cat_idx)
        m = CatBoostRegressor(thread_count=threads, random_seed=seed, verbose=0, loss_function="RMSE",
                              cat_features=cat_idx, allow_writing_files=False, **params)
        m.fit(Xtr, ytr)
    else:
        raise ValueError(lib)
    return m, Xap
