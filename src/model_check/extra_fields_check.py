"""EDA of the extra Nhà Tốt fields (coordinates, company_ad, #images/videos, project name): are they worth keeping?

Only descriptive statistics and linear fixed-effects regressions (no model comparison):
 1. coverage of each new field;
 2. price difference associated with each flag AFTER fixing the ward (ward fixed effects) and controlling log area,
    property type and floors (robust SE);
 3. how much of log(price/m2) is explained, out of sample (GroupKFold by house_group_id), by district, by ward, and by
    district + a polynomial in latitude/longitude.
Run (after notebook 03 and add_extra_fields.py): python src/model_check/extra_fields_check.py
Saves qc/extra_fields_coverage.csv, qc/extra_fields_flag_effects.csv, qc/extra_fields_location_r2.csv
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 200)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROC = os.path.join(ROOT, "data", "processed"); QC = os.path.join(PROC, "qc")

mg = pd.read_csv(os.path.join(PROC, "housing_merged.csv"), low_memory=False)
raw = pd.read_csv(os.path.join(ROOT, "data", "raw", "nhatot_raw.csv"), dtype=str, keep_default_na=False, encoding="utf-8-sig")
EXTRA = ["company_ad", "contain_videos", "pty_project_name", "unique_street_id", "ward"]
raw = raw[["list_id"] + EXTRA].drop_duplicates("list_id").rename(columns={"ward": "nt_ward_code"})
df = mg[mg.source == "nhatot"].copy()
df["list_id"] = df.listing_id.astype(str)
df = df.merge(raw, on="list_id", how="left")
df = df[df.price_vnd.notna() & df.land_area_m2.notna() & df.district_old.notna() & df.ward.notna()].reset_index(drop=True)
found = df.nt_ward_code.notna() & (df.nt_ward_code != "")
print(f"Nhà Tốt rows {len(df):,}; found again in the 2nd crawl {found.sum():,} ({found.mean():.1%})")
df = df[found].reset_index(drop=True)
df["lppm2"] = np.log(df.price_vnd / df.land_area_m2)
df["f_company"] = (df.company_ad.str.lower() == "true").astype(int)
df["f_videos"] = pd.to_numeric(df.contain_videos, errors="coerce")
df["f_project"] = (df.pty_project_name.str.strip() != "").astype(int)

cov = pd.DataFrame({"field": ["latitude/longitude", "osm_id", "company_ad = True", "contain_videos present",
                              "pty_project_name non-empty", "unique_street_id present"],
                    "share_of_rows": [df.latitude.notna().mean(), df.osm_id.notna().mean(), df.f_company.mean(),
                                      df.f_videos.notna().mean(), df.f_project.mean(), (df.unique_street_id != "").mean()]}).round(4)
print("\n=== 1. coverage (share of the rows found again) ===\n" + cov.to_string(index=False))
cov.to_csv(os.path.join(QC, "extra_fields_coverage.csv"), index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ 2. flag effects within ward
d = df.copy()
d["wardkey"] = d.province.astype(str) + "|" + d.district_old.astype(str) + "|" + d.ward.astype(str)
d["log_area"] = np.log(d.land_area_m2)
d["floors"] = pd.to_numeric(d.num_floors, errors="coerce")
types = pd.get_dummies(d.property_type.astype("string"), drop_first=True, dtype=float)
d["vid"] = (d.f_videos == 1).astype(int)   # contain_videos is a code 1/2 (meaning not documented)


def fe_effect(var, extra_controls, dd=None, tt=None):
    dd = d if dd is None else dd; tt = types if tt is None else tt
    cols = [var] + extra_controls
    s = dd.dropna(subset=cols + ["floors"]).copy()
    Z = pd.concat([s[cols], s[["log_area", "floors"]], tt.loc[s.index]], axis=1).astype(float)
    y = s.lppm2.values
    g = s.wardkey.values
    Zd = Z.values - pd.DataFrame(Z.values).groupby(g).transform("mean").values
    yd = y - pd.Series(y).groupby(g).transform("mean").values
    beta, *_ = np.linalg.lstsq(Zd, yd, rcond=None)
    e = yd - Zd @ beta
    n, k = Zd.shape; ng = len(set(g))
    XtXi = np.linalg.pinv(Zd.T @ Zd)
    meat = (Zd * e[:, None]).T @ (Zd * e[:, None])
    V = XtXi @ meat @ XtXi * n / max(n - k - ng, 1)
    return float(beta[0]), float(np.sqrt(V[0, 0])), len(s)


rows = []
for nm, var in [("company_ad = True (tin doanh nghiệp/môi giới)", "f_company"), ("có tên dự án", "f_project"), ("contain_videos = 1 (mã chưa rõ nghĩa) so với 2", "vid")]:
    b, se, n = fe_effect(var, [])
    rows.append(dict(field=nm, n=n, effect_log_points=round(b, 4), approx_pct=round((np.exp(b) - 1) * 100, 1), se=round(se, 4),
                     ci95_lo_pct=round((np.exp(b - 1.96 * se) - 1) * 100, 1), ci95_hi_pct=round((np.exp(b + 1.96 * se) - 1) * 100, 1)))
eff = pd.DataFrame(rows)
print("\n=== 2. price/m2 difference after fixing ward (ward fixed effects) + log area + floors + property type ===\n" + eff.to_string(index=False))
eff.to_csv(os.path.join(QC, "extra_fields_flag_effects.csv"), index=False, encoding="utf-8-sig")
# Alonhadat: the 'chính chủ' box (restored from the raw file)
A = mg[(mg.source == "alonhadat") & mg.price_vnd.notna() & mg.land_area_m2.notna() & mg.ward.notna()].copy().reset_index(drop=True)
A["lppm2"] = np.log(A.price_vnd / A.land_area_m2); A["log_area"] = np.log(A.land_area_m2); A["floors"] = pd.to_numeric(A.num_floors, errors="coerce")
A["wardkey"] = A.province.astype(str) + "|" + A.district_old.astype(str) + "|" + A.ward.astype(str)
A["owner"] = A.is_owner_listing.fillna(0).astype(int)
tA = pd.get_dummies(A.property_type.astype("string"), drop_first=True, dtype=float)
print(f"\nAlonhadat in the merged table: {len(A):,} ads; 'chính chủ' ticked: {int(A.owner.sum())} ({A.owner.mean():.2%})")
if A.owner.sum() >= 5:
    b, se, n = fe_effect("owner", [], A, tA)
    print(f"  chính chủ vs not ticked, ward FE + controls: {(np.exp(b)-1)*100:+.1f}% (95% CI {(np.exp(b-1.96*se)-1)*100:+.1f}% .. {(np.exp(b+1.96*se)-1)*100:+.1f}%), n={n}")
raw_gap = d.groupby("f_company").lppm2.median()
print("\nuncontrolled median log(price/m2): company_ad=True minus absent =", round(float(raw_gap.get(1, np.nan) - raw_gap.get(0, np.nan)), 4),
      "| share company_ad:", round(d.f_company.mean(), 3))
print("company_ad share by province (top):", d.groupby("province").f_company.agg(["mean", "size"]).sort_values("size", ascending=False).head(5).round(3).to_dict("index"))

# ------------------------------------------------------------------ 3. coordinates vs district / ward (out of sample R2)
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
L = df[df.latitude.notna()].copy().reset_index(drop=True)
L["dkey"] = L.province.astype(str) + "|" + L.district_old.astype(str)
L["wkey"] = L.dkey + "|" + L.ward.astype(str)
print(f"\nrows with coordinates for part 3: {len(L):,}")
y3 = L.lppm2.values
la = np.log(L.land_area_m2.values); la = (la - la.mean()) / la.std()
x, z = (L.latitude.values - L.latitude.mean()) / L.latitude.std(), (L.longitude.values - L.longitude.mean()) / L.longitude.std()
POLY = np.c_[tuple(x ** i * z ** j for i in range(4) for j in range(4 - i) if i + j > 0)]


def cv_r2(cat_cols, use_poly, seed=0, k=5, alpha=3.0):
    ug = pd.unique(L.house_group_id); rng = np.random.RandomState(seed); rng.shuffle(ug)
    fid = L.house_group_id.map({g: i % k for i, g in enumerate(ug)}).values
    pr = np.zeros(len(L))
    for f in range(k):
        tr, te = fid != f, fid == f
        parts_tr, parts_te = [sparse.csr_matrix(la[tr, None])], [sparse.csr_matrix(la[te, None])]
        for c in cat_cols:                      # unseen levels get all-zero rows: the coarser levels still apply
            enc = OneHotEncoder(handle_unknown="ignore").fit(L.loc[tr, [c]])
            parts_tr.append(enc.transform(L.loc[tr, [c]])); parts_te.append(enc.transform(L.loc[te, [c]]))
        if use_poly:
            parts_tr.append(sparse.csr_matrix(POLY[tr])); parts_te.append(sparse.csr_matrix(POLY[te]))
        m = Ridge(alpha=alpha).fit(sparse.hstack(parts_tr).tocsr(), y3[tr])
        pr[te] = m.predict(sparse.hstack(parts_te).tocsr())
    return 1 - ((y3 - pr) ** 2).sum() / ((y3 - y3.mean()) ** 2).sum()


r = pd.DataFrame([
    dict(model="tỉnh + log diện tích", r2=cv_r2(["province"], False)),
    dict(model="tỉnh + quận cũ + log diện tích", r2=cv_r2(["province", "dkey"], False)),
    dict(model="tỉnh + quận cũ + phường + log diện tích", r2=cv_r2(["province", "dkey", "wkey"], False)),
    dict(model="tỉnh + đa thức bậc 3 của (lat, lon) + log diện tích", r2=cv_r2(["province"], True)),
    dict(model="tỉnh + quận cũ + đa thức bậc 3 của (lat, lon) + log diện tích", r2=cv_r2(["province", "dkey"], True))]).round(4)
print("\n=== 3. out-of-sample R2 for log(price/m2) (GroupKFold by house_group_id), Ridge ===\n" + r.to_string(index=False))
r.to_csv(os.path.join(QC, "extra_fields_location_r2.csv"), index=False, encoding="utf-8-sig")
