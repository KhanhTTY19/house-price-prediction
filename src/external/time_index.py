"""Hedonic time-dummy price index (composition-controlled) from the harmonised external table.

For each city (Hà Nội, Hồ Chí Minh):
    log(price/m2) = district FE + b1*log(area) + b2*log(area)^2 + frontage_type + property_group + month dummies
The month coefficients (exp -> %) are the price level at constant location / size / position.
Outputs (data/processed/qc): time_index_<city>.csv, time_raw_vs_adjusted.csv, time_source_bias.csv,
time_hcm_official_series.csv, time_summary.json
Run: python src/external/time_index.py
"""
import json
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "data", "processed")
QC = os.path.join(OUT, "qc")
MIN_ROWS_MONTH = 300      # a month needs >= 300 listings in the city to get its own coefficient
MIN_ROWS_DISTRICT = 30


def onehot(codes, k):
    n = len(codes)
    return sp.csr_matrix((np.ones(n), (np.arange(n), codes)), shape=(n, k))


def hedonic(df, period_col="period", ref=None, extra_cat=None):
    """Return DataFrame(period, coef, pct_vs_ref, n, se) + dict with fit info."""
    df = df.dropna(subset=["district_key", period_col]).copy()
    vc = df.district_key.value_counts()
    df = df[df.district_key.isin(vc[vc >= MIN_ROWS_DISTRICT].index)]
    pc = df[period_col].value_counts()
    df = df[df[period_col].isin(pc[pc >= MIN_ROWS_MONTH].index)]
    y = np.log(df.ppm2_vnd.values)
    la = np.log(df.area_m2.values); la = la - la.mean()
    d_codes, d_levels = pd.factorize(df.district_key)
    periods = sorted(df[period_col].unique())
    ref = ref if ref in periods else periods[0]
    p_levels = [p for p in periods if p != ref]
    p_map = {p: i for i, p in enumerate(p_levels)}
    p_idx = df[period_col].map(p_map)
    P = sp.csr_matrix((np.ones(p_idx.notna().sum()), (np.where(p_idx.notna())[0], p_idx.dropna().astype(int).values)),
                      shape=(len(df), len(p_levels)))
    ft = df.frontage_type.fillna("unk")
    F = sp.hstack([sp.csr_matrix((ft == "hẻm/ngõ").values.astype(float)).T,
                   sp.csr_matrix((ft == "mặt phố").values.astype(float)).T,
                   sp.csr_matrix((df.property_group == "Biệt thự/Shophouse").values.astype(float)).T])
    blocks = [onehot(d_codes, len(d_levels)), sp.csr_matrix(np.c_[la, la ** 2]), F, P]
    if extra_cat is not None:
        e_codes, e_levels = pd.factorize(df[extra_cat])
        blocks.append(onehot(e_codes, len(e_levels))[:, 1:])
    X = sp.hstack(blocks).tocsr()
    sol = lsqr(X, y, atol=1e-10, btol=1e-10, iter_lim=3000)[0]
    resid = y - X @ sol
    k0 = len(d_levels) + 2 + 3
    coefs = sol[k0:k0 + len(p_levels)]
    sd = resid.std()
    n_by = df[period_col].value_counts()
    rows = [dict(period=ref, coef=0.0, n=int(n_by[ref]), se=0.0)]
    for p, c in zip(p_levels, coefs):
        rows.append(dict(period=p, coef=float(c), n=int(n_by[p]), se=float(sd / np.sqrt(n_by[p]))))
    res = pd.DataFrame(rows).sort_values("period").reset_index(drop=True)
    res["index_pct_vs_ref"] = (np.exp(res.coef) - 1) * 100
    res["lo95"] = (np.exp(res.coef - 1.96 * res.se) - 1) * 100
    res["hi95"] = (np.exp(res.coef + 1.96 * res.se) - 1) * 100
    info = dict(n=len(df), resid_sd=float(sd), r2=float(1 - resid.var() / y.var()), ref=ref,
                b_area=float(sol[len(d_levels)]), b_hem=float(sol[len(d_levels) + 2]),
                b_matpho=float(sol[len(d_levels) + 3]), b_villa=float(sol[len(d_levels) + 4]))
    return res, info


if __name__ == "__main__":
    a = pd.read_parquet(os.path.join(OUT, "external_listings.parquet"))
    a["posted_date"] = pd.to_datetime(a.posted_date)
    # period label: month for dated windows; kaggle_2024 undated stays one block labelled by source
    a["period"] = a.posted_date.dt.to_period("M").astype("string")
    a.loc[a.window == "kaggle_2024_undated", "period"] = "2024 (Kaggle, không rõ tháng)"
    a = a[~((a.window == "ours_2026_11") & (a.posted_date < "2026-10-01"))]  # 43+156 old tail posts of our crawl
    summary = {}
    for city in ["Hà Nội", "Hồ Chí Minh"]:
        c = a[a.province_new == city]
        res, info = hedonic(c, ref="2025-06")
        # which window each period belongs to
        wmap = c.groupby("period").window.agg(lambda s: s.mode().iat[0])
        res["window"] = res.period.map(wmap)
        slug = "hanoi" if city == "Hà Nội" else "hcm"
        res.to_csv(os.path.join(QC, f"time_index_{slug}.csv"), index=False, encoding="utf-8-sig")
        summary[slug] = info
        print("=====", city, info); print(res[["period", "window", "n", "index_pct_vs_ref", "lo95", "hi95"]].round(1).to_string())
        raw = c.groupby("period").agg(n=("ppm2_vnd", "size"), raw_median_mil=("ppm2_vnd", lambda s: s.median() / 1e6)).reset_index()
        raw["city"] = city
        summary.setdefault("raw", []).append(raw)
    pd.concat(summary.pop("raw")).to_csv(os.path.join(QC, "time_raw_vs_adjusted.csv"), index=False, encoding="utf-8-sig")

    # ---- source bias: two independent HCM sources over the same months (2022-11..2023-12)
    h = a[(a.province_new == "Hồ Chí Minh") & a.window.isin(["s1_2023_24", "hcm_crawl_2022_23"]) &
          a.posted_date.between("2022-11-01", "2023-12-31")]
    res_b, info_b = hedonic(h, ref="2023-02", extra_cat="window")
    # recover the window coefficient by a direct regression of the residual structure: refit with window dummy only
    h2 = h.dropna(subset=["district_key"]).copy()
    r2, i2 = hedonic(h2.assign(period=h2.period + "|" + h2.window), ref="2023-02|s1_2023_24")
    r2["win"] = r2.period.str.split("|").str[1]; r2["month"] = r2.period.str.split("|").str[0]
    piv = r2.pivot(index="month", columns="win", values="index_pct_vs_ref")
    piv["gap_pct_crawl_vs_s1"] = ((1 + piv["hcm_crawl_2022_23"] / 100) / (1 + piv["s1_2023_24"] / 100) - 1) * 100
    piv.round(1).to_csv(os.path.join(QC, "time_source_bias.csv"), encoding="utf-8-sig")
    print("===== source bias (HCM, same months, two independent sources)"); print(piv.round(1).to_string())
    summary["source_bias_hcm_median_gap_pct"] = float(piv.gap_pct_crawl_vs_s1.dropna().median()) if piv.gap_pct_crawl_vs_s1.notna().any() else None

    # ---- HousePricingHCM.csv : daily series per district, rebased (unit unknown -> index only)
    s = pd.read_csv(os.path.join(ROOT, "data", "external", "HousePricingHCM.csv"))
    s["Date"] = pd.to_datetime(s.Date, format="%m/%d/%Y", errors="coerce")
    s = s.dropna(subset=["Date"]).set_index("Date")
    m = s.resample("QS").mean()
    idx = m.div(m.iloc[0]) * 100
    idx["median_district_index"] = idx.median(axis=1)
    idx.round(1).to_csv(os.path.join(QC, "time_hcm_official_series.csv"), encoding="utf-8-sig")
    print("===== HousePricingHCM quarterly (rebased 2017Q1=100)"); print(idx[["District 1", "District 7", "median_district_index"]].round(0).iloc[::2].to_string())
    summary["hcm_series_first_last"] = [str(s.index.min().date()), str(s.index.max().date())]
    json.dump(summary, open(os.path.join(QC, "time_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
