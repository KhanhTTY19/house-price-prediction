"""D1 - price-drift adjustment for predictions used months after training.

The model is trained on listings from Oct-Nov 2026. The hedonic index estimated on the external `tinixai`
source (time_forward_test.py, "train trend") gives a monthly log-price slope per city. Applying it is an
extrapolation; it removes the systematic bias a static model has when the market moves, it does not make
individual predictions sharper (see docs/tai_lieu_du_lieu_ngoai_va_thoi_gian.md, section 6.2).
"""
import os
import re

import numpy as np
import pandas as pd

from .data import QC

REF_MONTH = "2026-11"  # centre of the training window
FALLBACK_SLOPE = {"Hà Nội": 0.0157, "Hồ Chí Minh": 0.0042}  # log price per month, from time_forward_test.csv


def load_slopes():
    path = os.path.join(QC, "time_forward_test.csv")
    out = dict(FALLBACK_SLOPE)
    if os.path.exists(path):
        t = pd.read_csv(path)
        for r in t[t.model.astype(str).str.startswith("train trend")].itertuples():
            m = re.search(r"slope=([-0-9.]+)", str(r.month))
            if m:
                out[r.city] = float(m.group(1))
    return out


def months_between(a, b):
    ya, ma = (int(x) for x in a.split("-"))
    yb, mb = (int(x) for x in b.split("-"))
    return (yb - ya) * 12 + (mb - ma)


def adjust_for_month(pred_log, province, target_month, ref_month=REF_MONTH, slopes=None, default_slope=0.0):
    """Add the extrapolated city trend to log predictions. Provinces without a slope use `default_slope`."""
    slopes = slopes or load_slopes()
    k = months_between(ref_month, target_month)
    s = np.array([slopes.get(p, default_slope) for p in np.asarray(province)])
    return np.asarray(pred_log, float) + k * s


def example_table(price_vnd=5.85e9):
    rows = []
    slopes = load_slopes()
    for city in ["Hà Nội", "Hồ Chí Minh"]:
        for tm in ["2026-12", "2027-01", "2027-03", "2027-06"]:
            adj = adjust_for_month(np.log([price_vnd]), [city], tm, slopes=slopes)[0]
            rows.append(dict(city=city, target_month=tm, months_ahead=months_between(REF_MONTH, tm),
                             slope_log_per_month=slopes[city], price_at_ref_ty=price_vnd / 1e9,
                             price_adjusted_ty=round(np.exp(adj) / 1e9, 3),
                             change_pct=round((np.exp(adj) / price_vnd - 1) * 100, 1)))
    return pd.DataFrame(rows)
