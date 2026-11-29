"""Metrics on the price scale (percentage errors) and on the log scale (R²), plus error breakdowns."""
import numpy as np
import pandas as pd


def metrics(y_log, p_log):
    y_log, p_log = np.asarray(y_log, float), np.asarray(p_log, float)
    err = np.exp(p_log) - np.exp(y_log)          # VND
    ape = np.abs(err) / np.exp(y_log)
    d = p_log - y_log
    ss = ((y_log - y_log.mean()) ** 2).sum()
    return dict(
        medAPE=float(np.median(ape)), MAPE=float(ape.mean()),
        MAE_trieu=float(np.abs(err).mean() / 1e6), MedAE_trieu=float(np.median(np.abs(err)) / 1e6),
        RMSE_trieu=float(np.sqrt((err ** 2).mean()) / 1e6),
        within10=float((ape <= .10).mean()), within20=float((ape <= .20).mean()),
        R2=float(1 - (d ** 2).sum() / ss) if ss > 0 else float("nan"),
        RMSE_log=float(np.sqrt((d ** 2).mean())),
        bias_med_pct=float((np.exp(np.median(d)) - 1) * 100),   # + = predicts too high
        bias_mean_pct=float((np.exp(d.mean()) - 1) * 100),
    )


def price_deciles(y_log, k=10):
    return pd.qcut(np.exp(np.asarray(y_log)), k, labels=[f"D{i}" for i in range(1, k + 1)])


def province_group(s):
    s = pd.Series(np.asarray(s))
    return np.where(s.isin(["Hồ Chí Minh", "Hà Nội", "Đà Nẵng"]), s, "Other provinces")


def breakdown(y_log, p_log, labels, name):
    """One row per group: n, median price, medAPE, within20, median bias %."""
    y_log, p_log = np.asarray(y_log, float), np.asarray(p_log, float)
    df = pd.DataFrame({"g": np.asarray(labels), "y": y_log, "p": p_log})
    rows = []
    for g, sub in df.groupby("g", observed=True, sort=False):
        m = metrics(sub.y.values, sub.p.values)
        rows.append(dict(dimension=name, group=str(g), n=len(sub), price_med_ty=float(np.exp(sub.y).median() / 1e9),
                         medAPE=m["medAPE"], within20=m["within20"], bias_med_pct=m["bias_med_pct"]))
    return pd.DataFrame(rows)


def error_breakdown(d, y_log, p_log):
    """d: dev DataFrame aligned with y_log/p_log. Returns the standard set of breakdowns."""
    parts = [
        breakdown(y_log, p_log, price_deciles(y_log), "price_decile"),
        breakdown(y_log, p_log, province_group(d.province.values), "province_group"),
        breakdown(y_log, p_log, d.source.values, "source"),
        breakdown(y_log, p_log, d.property_type.values, "property_type"),
    ]
    return pd.concat(parts, ignore_index=True)


def coverage(y_log, lo_log, hi_log):
    y_log, lo_log, hi_log = (np.asarray(a, float) for a in (y_log, lo_log, hi_log))
    inside = (y_log >= lo_log) & (y_log <= hi_log)
    width = np.exp(hi_log - lo_log) - 1  # relative width on the price scale
    return dict(coverage=float(inside.mean()), width_med_rel=float(np.median(width)))
