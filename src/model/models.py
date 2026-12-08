"""One `fit_predict` for the seven methods compared in the project, so that every script treats them the same way.
The learners live in two files, one per family:
    models_linear_tree.py   OLS, Ridge, decision tree, random forest
    models_boosting.py      XGBoost, CatBoost with our target encoding (cat_te)
"base" (district encoding of log price per m2 + log area, no learning) is computed in run_ablation.run_fit.
"""
import numpy as np
from threadpoolctl import threadpool_limits

from . import models_boosting as _boost
from . import models_linear_tree as _lin

METHODS = ["base", "ols", "ridge", "dtree", "rf", "xgb", "cat_te"]


def fit_predict(name, params, Xtr, ytr, Xap, cat_idx, seed=0, threads=4, return_model=False):
    """Fit one model on (Xtr, ytr) and predict Xap (log price)."""
    lib = name.split("_")[0]
    params = dict(params or {})
    with threadpool_limits(limits=threads):
        if lib in _lin.NAMES:
            m = _lin.fit(lib, params, Xtr, ytr, cat_idx, seed, threads)
        else:
            m, Xap = _boost.fit(lib, params, Xtr, ytr, Xap, cat_idx, seed, threads)
        pred = np.asarray(m.predict(Xap), dtype=float)
    return (pred, m) if return_model else pred
