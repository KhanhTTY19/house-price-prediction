"""Model factory shared by every script: one `fit_predict` for all learners, the random-search spaces and the
hand-set defaults. The learners themselves live in two files, one per family:
    models_linear_tree.py   OLS, Ridge, LASSO, decision tree, random forest
    models_boosting.py      HistGradientBoosting, LightGBM, XGBoost, CatBoost
fit_predict(name, params, Xtr, ytr, Xap, cat_idx, ...) hides the library differences (categorical handling, thread
count, sample weights, quantile loss) so that the comparison script treats every model the same way.
"""
import math

import numpy as np
from sklearn.model_selection import ParameterSampler
from threadpoolctl import threadpool_limits

from . import models_boosting as _boost
from . import models_linear_tree as _lin
from .models_boosting import _as_category, _cat_strings, _nan_negative  # noqa: F401  (re-exported for callers)

SPACES = {**_lin.SPACES, **_boost.SPACES}
DEFAULTS = {**_lin.DEFAULTS, **_boost.DEFAULTS}


def available():
    return ["base"] + _lin.NAMES + _boost.available()


def sample_configs(name, n_iter, seed=0):
    space = SPACES[name]
    total = math.prod(len(v) for v in space.values())
    return [dict(p) for p in ParameterSampler(space, n_iter=min(n_iter, total), random_state=seed)]


def fit_predict(name, params, Xtr, ytr, Xap, cat_idx, seed=0, threads=4, sample_weight=None, quantile=None,
                return_model=False):
    """Fit one model on (Xtr, ytr) and predict Xap. `quantile` switches the boosting models to the pinball loss."""
    lib = name.split("_")[0]
    params = dict(params or {})
    with threadpool_limits(limits=threads):
        if lib in _lin.NAMES:
            m = _lin.fit(lib, params, Xtr, ytr, cat_idx, seed, threads, sample_weight)
        else:
            m, Xap = _boost.fit(lib, params, Xtr, ytr, Xap, cat_idx, seed, threads, sample_weight, quantile)
        pred = np.asarray(m.predict(Xap), dtype=float)
    return (pred, m) if return_model else pred
