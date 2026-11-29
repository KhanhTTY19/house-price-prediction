"""Round-2 feature add-ons, all fitted inside the fold where they read the target.

ext   external street / district price priors (ext_prior.csv; built from external prices only -> row-wise join)
geo   street-centroid coordinates (geocode_streets.csv) + distance to the city centre; `knn` adds the median
      log(price/m2) of the k nearest TRAIN listings (out-of-fold inside the train part)
emb   sentence embeddings of title + description -> ridge on the location residual (OOF inside train) + PCA comps
weight  sample weights against re-posted listings: 1 / (listings of the house in train), or sqrt of that
"""
import os

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.neighbors import BallTree

from .data import PROC, ROOT, group_folds
from .run_improve import Pack, build_mats

EXT = os.path.join(ROOT, "data", "external")
EARTH_KM = 6371.0
CENTRES = {"Hồ Chí Minh": (10.7798, 106.6990), "Hà Nội": (21.0287, 105.8524), "Đà Nẵng": (16.0678, 108.2208),
           "Hải Phòng": (20.8449, 106.6881), "Cần Thơ": (10.0452, 105.7469), "Khánh Hòa": (12.2388, 109.1967)}
EXT_COLS_ALL = None  # all ext_* columns
EXT_COLS_SMALL = ["ext_d_med", "ext_s_shrunk", "ext_s_n", "ext_s_premium", "ext_sf_shrunk"]


class Pack2(Pack):
    def __init__(self, X, keys, native, y, groups, txt, texts, ext=None, geo=None, emb=None, posted=None):
        super().__init__(X, keys, native, y, groups, txt, texts)
        self.ext, self.geo, self.emb, self.posted = ext, geo, emb, posted


# ---- tables ---------------------------------------------------------------------------------------------
def load_ext(d):
    t = pd.read_csv(os.path.join(PROC, "ext_prior.csv")).set_index("listing_uid")
    p = os.path.join(PROC, "ext_model.csv")
    if os.path.exists(p):  # transfer model trained on the external listings (ext_model.py)
        t = t.join(pd.read_csv(p).set_index("listing_uid"), how="left")
    return t.reindex(d.listing_uid.values).reset_index(drop=True)


def _combo_key(df):
    return (df.province.astype(str) + "|" + df.district_old.astype(str) + "|" + df.ward.fillna("").astype(str)
            + "|" + df.street.fillna("").astype(str))


def load_geo(d):
    """Coordinates per listing from several sources, best available first:
    0 street (Nominatim or OSM extract within 4 km of the ward centroid), 1 street, less sure (OSM segment within
    12 km, or external-listing street centroid), 2 ward centroid, 3 district, 4 province, 5 none."""
    n = len(d)
    out = pd.DataFrame({"lat": np.full(n, np.nan), "lon": np.full(n, np.nan), "geo_level": np.full(n, 5),
                        "geo_src": np.array(["none"] * n, dtype=object)})
    key = _combo_key(d).values

    def fill(table, keys_tab, level, src):
        m = pd.DataFrame({"lat": table.lat.astype(float).values, "lon": table.lon.astype(float).values}, index=keys_tab)
        m = m[~m.index.duplicated()]
        hit = m.reindex(key)
        use = out.lat.isna().values & hit.lat.notna().values
        out.loc[use, "lat"], out.loc[use, "lon"] = hit.lat.values[use], hit.lon.values[use]
        out.loc[use, "geo_level"], out.loc[use, "geo_src"] = level, src
        return int(use.sum())

    log = {}
    p = os.path.join(EXT, "geocode_streets.csv")
    nom = None
    if os.path.exists(p):
        nom = pd.read_csv(p, keep_default_na=False)
        nom = nom[nom.lat.astype(str) != ""]
        nom["ward"] = nom.ward.replace("", np.nan)
        nom["street"] = nom.street.replace("", np.nan)
        st = nom[nom.geo_level.str.startswith("street")]
        log["nominatim_street"] = fill(st, _combo_key(st).values, 0, "nominatim")
    p = os.path.join(EXT, "osm_streets.csv")
    if os.path.exists(p):
        osm = pd.read_csv(p)
        near = osm[osm.level == "osm_street"]
        log["osm_street"] = fill(near, _combo_key(near).values, 0, "osm")
        far = osm[osm.level == "osm_street_far"]
        log["osm_street_far"] = fill(far, _combo_key(far).values, 1, "osm_far")
    p = os.path.join(EXT, "street_coords_ext.csv")
    if os.path.exists(p):
        from ..external.address import spatial_key
        from .ext_prior import street_key
        e = pd.read_csv(p)
        kd = pd.Series([spatial_key(a, b) for a, b in zip(d.province, d.district_old)], index=d.index).fillna("")
        ks = (kd + "|" + d.street.fillna("").map(street_key)).where(d.street.notna(), "")
        m = e.set_index("key_s")[["lat", "lon"]].reindex(ks.values)
        use = out.lat.isna().values & m.lat.notna().values
        out.loc[use, "lat"], out.loc[use, "lon"] = m.lat.values[use], m.lon.values[use]
        out.loc[use, "geo_level"], out.loc[use, "geo_src"] = 1, "ext_listings"
        log["ext_street"] = int(use.sum())
    p = os.path.join(EXT, "geocode_wards.csv")
    if os.path.exists(p):
        w = pd.read_csv(p)
        wk = (w.province.astype(str) + "|" + w.ward.astype(str)).values
        m = pd.DataFrame({"lat": w.lat.values, "lon": w.lon.values}, index=wk)
        m = m[~m.index.duplicated()].reindex((d.province.astype(str) + "|" + d.ward.fillna("").astype(str)).values)
        use = out.lat.isna().values & m.lat.notna().values
        out.loc[use, "lat"], out.loc[use, "lon"] = m.lat.values[use], m.lon.values[use]
        out.loc[use, "geo_level"], out.loc[use, "geo_src"] = 2, "ward"
        log["ward"] = int(use.sum())
    if nom is not None:
        for lv, code in [("ward", 2), ("district", 3), ("province", 4)]:
            t = nom[nom.geo_level == lv]
            log["nominatim_" + lv] = fill(t, _combo_key(t).values, code, "nominatim_" + lv)
    out["geo_level"] = out.geo_level.astype(int)
    out.attrs["sources"] = log
    cen = pd.DataFrame({"lat": out.lat, "lon": out.lon, "p": d.province.values}).groupby("p")[["lat", "lon"]].median()
    clat = d.province.map(lambda p: CENTRES.get(p, (np.nan, np.nan))[0]).values.astype(float)
    clon = d.province.map(lambda p: CENTRES.get(p, (np.nan, np.nan))[1]).values.astype(float)
    clat = np.where(np.isnan(clat), d.province.map(cen.lat).values, clat)
    clon = np.where(np.isnan(clon), d.province.map(cen.lon).values, clon)
    out["dist_centre_km"] = haversine(out.lat.values, out.lon.values, clat, clon)
    out["rot45_a"] = out.lat + out.lon
    out["rot45_b"] = out.lat - out.lon
    # geographic neighbour prior from external listings with coordinates and prices (HCM, 11-12/2025)
    p = os.path.join(EXT, "ext_listings_coords.csv")
    if os.path.exists(p):
        L = pd.read_csv(p)
        tree = BallTree(np.radians(L[["lat", "lon"]].values), metric="haversine")
        ok = out.lat.notna().values
        q = np.radians(out.loc[ok, ["lat", "lon"]].values)
        for k in (10, 30):
            dist, ind = tree.query(q, k=k)
            v, dk = np.full(n, np.nan), np.full(n, np.nan)
            v[ok] = np.median(L.z.values[ind], 1)
            dk[ok] = dist.mean(1) * EARTH_KM
            # only meaningful where the neighbours are close (the external set covers HCM only)
            far = dk > 3.0
            v[far], dk[far] = np.nan, np.nan
            out[f"extknn{k}_z"], out[f"extknn{k}_km"] = v, dk
        log["ext_knn_rows"] = int(np.isfinite(out["extknn10_z"]).sum())
    return out


def load_emb(d, name):
    E = np.load(os.path.join(PROC, f"text_emb_{name}.npy"))
    uids = pd.read_csv(os.path.join(PROC, "text_emb_uids.csv")).listing_uid.values
    pos = pd.Series(np.arange(len(uids)), index=uids).reindex(d.listing_uid.values).values
    assert not np.isnan(pos).any(), "embeddings do not cover all rows"
    return E[pos.astype(int)]


def haversine(lat1, lon1, lat2, lon2):
    a, b, c, e = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((e - b) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(h))


# ---- in-fold pieces --------------------------------------------------------------------------------------
def knn_feature(geo, z, groups, tr, ap, ks=(10, 30), seed=0):
    """Median z of the k nearest train listings (haversine). Train rows: out-of-fold inside train."""
    ok_tr = tr[~np.isnan(geo.lat.values[tr])]
    def fit_apply(fit_idx, app_idx):
        cols = {}
        pts = np.radians(np.c_[geo.lat.values[fit_idx], geo.lon.values[fit_idx]])
        tree = BallTree(pts, metric="haversine")
        q_ok = app_idx[~np.isnan(geo.lat.values[app_idx])]
        q = np.radians(np.c_[geo.lat.values[q_ok], geo.lon.values[q_ok]])
        kmax = min(max(ks), len(fit_idx))
        dist, ind = tree.query(q, k=kmax)
        zz = z[fit_idx][ind]
        for k in ks:
            k = min(k, kmax)
            v = np.full(len(app_idx), np.nan)
            v[np.isin(app_idx, q_ok)] = np.median(zz[:, :k], 1)
            cols[f"knn{k}_z"] = v
            dd = np.full(len(app_idx), np.nan)
            dd[np.isin(app_idx, q_ok)] = dist[:, :k].mean(1) * EARTH_KM
            cols[f"knn{k}_km"] = dd
        return pd.DataFrame(cols)
    # OOF for the train rows
    fid = group_folds(groups[tr], 5, seed)
    parts = []
    for f in range(5):
        a_, b_ = tr[fid != f], tr[fid == f]
        a_ = a_[~np.isnan(geo.lat.values[a_])]
        p = fit_apply(a_, b_)
        p.index = np.where(fid == f)[0]
        parts.append(p)
    ftr = pd.concat(parts).sort_index().reset_index(drop=True)
    fap = fit_apply(ok_tr, ap)
    return ftr, fap


def emb_feature(E, resid_fn, groups, tr, ap, n_pca=16, alpha=10.0, seed=0):
    """Ridge on the residual (OOF inside train) + PCA components fitted on the train embeddings."""
    r = resid_fn(tr)
    fid = group_folds(groups[tr], 5, seed)
    oof = np.zeros(len(tr))
    for f in range(5):
        m = Ridge(alpha=alpha).fit(E[tr[fid != f]], r[fid != f])
        oof[fid == f] = m.predict(E[tr[fid == f]])
    m = Ridge(alpha=alpha).fit(E[tr], r)
    pap = m.predict(E[ap])
    ftr, fap = pd.DataFrame({"emb_ridge": oof}), pd.DataFrame({"emb_ridge": pap})
    if n_pca:
        pca = PCA(n_components=n_pca, random_state=seed).fit(E[tr])
        ctr, cap = pca.transform(E[tr]), pca.transform(E[ap])
        for j in range(n_pca):
            ftr[f"emb_pc{j}"], fap[f"emb_pc{j}"] = ctr[:, j], cap[:, j]
    return ftr, fap


def group_weights(groups, tr, mode):
    s = pd.Series(groups[tr])
    n = s.map(s.value_counts()).values.astype(float)
    if mode == "inv_group":
        return 1.0 / n
    if mode == "sqrt_inv_group":
        return 1.0 / np.sqrt(n)
    raise ValueError(mode)


def build_mats2(pack, cfg, tr, va, seed):
    """run_improve.build_mats + round-2 add-ons. Returns Xtr, Xva, cat_idx, ytr, offset, weights, info."""
    Xtr, Xva, ci, ytr, off, info = build_mats(pack, cfg, tr, va, seed)
    z = pack.y - pack.X["log_area"].values
    add_tr, add_va = [], []
    if cfg.get("ext"):
        if cfg["ext"] == "small":
            cols = EXT_COLS_SMALL
        elif cfg["ext"] == "all_model":
            cols = [c for c in pack.ext.columns if c.startswith("ext_")]
        else:
            cols = [c for c in pack.ext.columns if c.startswith("ext_") and not c.startswith("ext_model")]
        add_tr.append(pack.ext.iloc[tr][cols].reset_index(drop=True))
        add_va.append(pack.ext.iloc[va][cols].reset_index(drop=True))
    if cfg.get("geo"):
        cols = ["lat", "lon", "dist_centre_km", "geo_level", "rot45_a", "rot45_b"]
        if cfg.get("geo") == "no_level":
            cols = ["lat", "lon", "dist_centre_km", "rot45_a", "rot45_b"]
        if cfg.get("extknn"):
            cols = cols + [c for c in pack.geo.columns if c.startswith("extknn")]
        add_tr.append(pack.geo.iloc[tr][cols].reset_index(drop=True))
        add_va.append(pack.geo.iloc[va][cols].reset_index(drop=True))
        if cfg.get("knn"):
            ktr, kva = knn_feature(pack.geo, z, pack.groups, tr, va, ks=tuple(cfg["knn"]), seed=seed)
            add_tr.append(ktr)
            add_va.append(kva)
    if cfg.get("emb"):
        def resid_fn(idx):
            col = "te_ward" if "te_ward" in Xtr else ("te_district" if "te_district" in Xtr else None)
            if col is not None and len(idx) == len(tr):
                return z[idx] - Xtr[col].values
            from .features import FeatureBuilder
            side = FeatureBuilder(pack.X, pack.keys, pack.native, pack.y, pack.groups, pack.txt).te_oof(idx, seed)
            return z[idx] - side["te_ward"].values
        etr, eva = emb_feature(pack.emb[cfg["emb"]], resid_fn, pack.groups, tr, va, n_pca=cfg.get("emb_pca", 16), seed=seed)
        add_tr.append(etr)
        add_va.append(eva)
    if add_tr:
        Xtr = pd.concat([Xtr.reset_index(drop=True)] + add_tr, axis=1)
        Xva = pd.concat([Xva.reset_index(drop=True)] + add_va, axis=1)
    w = group_weights(pack.groups, tr, cfg["weight"]) if cfg.get("weight") else None
    info["n_features"] = Xtr.shape[1]
    return Xtr, Xva, ci, ytr, off, w, info
