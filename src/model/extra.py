"""Round-2 feature add-ons (external price priors and coordinates), fitted inside the fold wherever they read
the target.

ext   external street / district price priors and the transfer-model prediction (ext_prior.csv, ext_model.csv;
      built from external prices only, so they are a plain row-wise join)
geo   coordinates + distance to the city centre; `knn` adds the median log(price/m2) of the k nearest TRAIN
      listings (out-of-fold inside the train part); `extknn` the same over external listings. Coordinate sources
      (cfg["geo"]): "old" = street centroids built from the address (Nominatim / OSM / external listings, round 2),
      "new" = the listing's own coordinates (Nhà Tốt API, Alonhadat OSM geocode verified against Nhà Tốt, data
      version 2), "new_strict" = own coordinates without the `district_plausible` level, "new_fb" = new_strict with
      the old method filling the gaps, "both" = new_fb and old side by side (old columns suffixed _old)
poster who posted the ad (is_company_ad, poster_is_business; data version 2)
emb   sentence embeddings of title + description (tables/embed_text.py) -> ridge on the location residual (OOF
      inside train) + PCA components. Measured in round 2 and NOT kept in the final model (D81).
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


GEO_SOURCES = ["old", "new", "new_strict", "new_fb", "both"]
GEO_COLS = ["lat", "lon", "geo_level", "geo_src"]
POSTER_COLS = ["is_company_ad", "poster_is_business"]


class Pack2(Pack):
    def __init__(self, X, keys, native, y, groups, txt, texts, ext=None, geo=None, emb=None, aux=None):
        super().__init__(X, keys, native, y, groups, txt, texts)
        # geo: one coordinate table (DataFrame) or {source name: table}
        self.ext, self.geo, self.emb, self.aux = ext, geo, emb or {}, aux


# ---- tables ---------------------------------------------------------------------------------------------
def load_ext(d):
    t = pd.read_csv(os.path.join(PROC, "ext_prior.csv")).set_index("listing_uid")
    p = os.path.join(PROC, "ext_model.csv")
    if os.path.exists(p):  # transfer model trained on the external listings (tables/external_model.py)
        t = t.join(pd.read_csv(p).set_index("listing_uid"), how="left")
    return t.reindex(d.listing_uid.values).reset_index(drop=True)


def _combo_key(df):
    return (df.province.astype(str) + "|" + df.district_old.astype(str) + "|" + df.ward.fillna("").astype(str)
            + "|" + df.street.fillna("").astype(str))


def old_coords(d):
    """Round-2 method: coordinates from the ADDRESS, several sources, best available first:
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
        from .tables.external_prices import street_key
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
    return out


def own_coords(d, strict=False):
    """The listing's own coordinates (data version 2, src/clean/add_extra_fields.py). Levels: 0 = Nhà Tốt point
    tied to an OpenStreetMap object or an Alonhadat geocode verified within 2 km of Nhà Tốt points on the same
    street; 1 = Nhà Tốt point without an OSM object (often shared by many listings); 3 = Alonhadat geocode only
    checked against the district (`district_plausible`, dropped when strict); 5 = none."""
    n = len(d)
    lat = pd.to_numeric(d["latitude"], errors="coerce").values if "latitude" in d else np.full(n, np.nan)
    lon = pd.to_numeric(d["longitude"], errors="coerce").values if "longitude" in d else np.full(n, np.nan)
    q = d["geo_quality"].fillna("").astype(str).values if "geo_quality" in d else np.array([""] * n)
    has_osm = d["osm_id"].notna().values if "osm_id" in d else np.zeros(n, bool)
    level = np.select([q == "api", q == "street_verified", q == "district_plausible"], [np.where(has_osm, 0, 1), 0, 3], 5)
    keep = np.isfinite(lat) & np.isfinite(lon) & (level < 5)
    if strict:
        keep &= q != "district_plausible"
    out = pd.DataFrame({"lat": np.where(keep, lat, np.nan), "lon": np.where(keep, lon, np.nan),
                        "geo_level": np.where(keep, level, 5).astype(int),
                        "geo_src": np.where(keep, np.char.add("own_", q.astype(str)), "none").astype(object)})
    out.attrs["sources"] = {f"own_{k}": int(((q == k) & keep).sum()) for k in ("api", "street_verified", "district_plausible")}
    return out


def load_geo(d, centres=None, source="old", old=None):
    """Coordinate table for one source (see the module docstring) plus the derived columns. `centres`: province ->
    (lat, lon) used for the distance feature, computed from the rows when not given. `old`: a precomputed
    old_coords(d), to avoid recomputing it for several sources."""
    if source == "old":
        out = (old if old is not None else old_coords(d)).copy()
    elif source in ("new", "new_strict"):
        out = own_coords(d, strict=(source == "new_strict"))
    elif source == "new_fb":
        out = own_coords(d, strict=True)
        o = old if old is not None else old_coords(d)
        miss = out.lat.isna().values & o.lat.notna().values
        for c in GEO_COLS:
            out.loc[miss, c] = o.loc[miss, c].values if c != "geo_src" else ("fb_" + o.loc[miss, c].astype(str)).values
        out.attrs["sources"]["fallback_old"] = int(miss.sum())
    else:
        raise ValueError(f"unknown coordinate source {source}")
    out["geo_level"] = out.geo_level.astype(int)
    out = finish_geo(out, d, centres)
    out.attrs["_d"] = d
    return out


def load_geo_sources(d, sources, centres=None):
    """{source: coordinate table} for the requested sources ("both" needs new_fb and old)."""
    need = [s for s in GEO_SOURCES if s in set(sources) | ({"new_fb", "old"} if "both" in sources else set()) and s != "both"]
    old = old_coords(d) if {"old", "new_fb"} & set(need) else None
    return {s: load_geo(d, centres, s, old=old) for s in need}


def geo_source_of(cfg):
    g = cfg.get("geo")
    if not g:
        return None
    return "old" if g is True or g == "no_level" else g


def geo_for_cfg(d, cfg, centres=None):
    """The coordinate tables a feature configuration needs ({source: table}), or None without coordinates."""
    src = geo_source_of(cfg)
    return None if src is None else load_geo_sources(d, [src], centres)


def with_coords(geo, rows, lat, lon, level, src_label):
    """Copy of the coordinate tables with the OWN-coordinate sources replaced on `rows` (the old, address-based
    table is left as it is, it already comes from the address). Used to score test rows the way the demo sees them."""
    out = {}
    for nm, g in geo.items():
        if nm == "old":
            out[nm] = g
            continue
        h = g[GEO_COLS].copy()
        h.attrs = dict(g.attrs)
        h.loc[rows, "lat"], h.loc[rows, "lon"] = lat, lon
        h.loc[rows, "geo_level"] = np.asarray(level).astype(int)
        h.loc[rows, "geo_src"] = src_label
        out[nm] = finish_geo(h, g.attrs["_d"], g.attrs.get("centres"))
        out[nm].attrs["_d"] = g.attrs["_d"]
    return out


def address_coords(d, fit_idx, app_idx, ref, old):
    """Coordinates a NEW listing gets from its address alone (the demo has no coordinate input by default):
    the median of the fit rows' coordinates (`ref`, e.g. own coordinates) on the same ward + street, then on the same
    district + street; else the old-method point when it is street level (levels 0-1); else the median of the fit
    rows in the same ward, then district. Returns (lat, lon, level) arrays for app_idx."""
    key_ws = (d.province.astype(str) + "|" + d.district_old.astype(str) + "|" + d.ward.fillna("").astype(str) + "|" + d.street.fillna("").astype(str)).values
    key_ds = (d.province.astype(str) + "|" + d.district_old.astype(str) + "|" + d.street.fillna("").astype(str)).values
    key_w = (d.province.astype(str) + "|" + d.district_old.astype(str) + "|" + d.ward.fillna("").astype(str)).values
    key_d = (d.province.astype(str) + "|" + d.district_old.astype(str)).values
    has_street = d.street.notna().values
    f = np.asarray(fit_idx)[np.isfinite(ref.lat.values[fit_idx])]
    lat, lon, lev = np.full(len(app_idx), np.nan), np.full(len(app_idx), np.nan), np.full(len(app_idx), 5)
    steps = [(key_ws, 0, has_street), (key_ds, 0, has_street), ("old", 1, None), (key_w, 2, None), (key_d, 3, None)]
    for key, level, valid in steps:
        todo = np.isnan(lat)
        if not todo.any():
            break
        if isinstance(key, str):
            ok = todo & (old.geo_level.values[app_idx] <= 1) & np.isfinite(old.lat.values[app_idx])
            lat[ok], lon[ok], lev[ok] = old.lat.values[app_idx][ok], old.lon.values[app_idx][ok], level
            continue
        g = pd.DataFrame({"k": key[f], "lat": ref.lat.values[f], "lon": ref.lon.values[f]})
        if valid is not None:
            g = g[valid[f]]
        med = g.groupby("k")[["lat", "lon"]].median()
        hit = med.reindex(key[app_idx])
        ok = todo & hit.lat.notna().values & (valid[app_idx] if valid is not None else True)
        lat[ok], lon[ok], lev[ok] = hit.lat.values[ok], hit.lon.values[ok], level
    return lat, lon, lev


def finish_geo(out, d, centres=None):
    """Derived columns from lat / lon: distance to the city centre, rotated axes, external-listing neighbour price."""
    n = len(d)
    log = out.attrs.get("sources", {})
    cen = pd.DataFrame({"lat": out.lat, "lon": out.lon, "p": d.province.values}).groupby("p")[["lat", "lon"]].median()
    if centres is None:
        centres = dict(CENTRES)
        centres.update({p: (float(r.lat), float(r.lon)) for p, r in cen.iterrows() if p not in centres})
    out.attrs["centres"] = centres
    clat = d.province.map(lambda p: centres.get(p, (np.nan, np.nan))[0]).values.astype(float)
    clon = d.province.map(lambda p: centres.get(p, (np.nan, np.nan))[1]).values.astype(float)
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
            v, dk = np.full(n, np.nan), np.full(n, np.nan)
            if ok.any():
                dist, ind = tree.query(q, k=k)
                v[ok] = np.median(L.z.values[ind], 1)
                dk[ok] = dist.mean(1) * EARTH_KM
            # only meaningful where the neighbours are close (the external set covers HCM only)
            far = dk > 3.0
            v[far], dk[far] = np.nan, np.nan
            out[f"extknn{k}_z"], out[f"extknn{k}_km"] = v, dk
        log["ext_knn_rows"] = int(np.isfinite(out["extknn10_z"]).sum())
    out.attrs["sources"] = log
    return out


def load_aux(d):
    """Who posted the ad (data version 2): numeric, NaN = unknown."""
    return pd.DataFrame({c: pd.to_numeric(d[c], errors="coerce").astype(float).values if c in d else np.full(len(d), np.nan)
                         for c in POSTER_COLS})


def load_emb(d, name):
    """Precomputed sentence embeddings (tables/embed_text.py) aligned to the rows of d."""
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
        if len(q_ok) == 0:  # no row to look up (e.g. listings scored without coordinates)
            return pd.DataFrame({f"knn{k}_{s}": np.full(len(app_idx), np.nan) for k in ks for s in ("z", "km")})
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


def emb_feature(E, resid, groups, tr, ap, n_pca=16, alpha=10.0, seed=0):
    """Ridge on the location residual (out-of-fold inside train) + PCA components fitted on the train embeddings."""
    fid = group_folds(groups[tr], 5, seed)
    oof = np.zeros(len(tr))
    for f in range(5):
        m = Ridge(alpha=alpha).fit(E[tr[fid != f]], resid[fid != f])
        oof[fid == f] = m.predict(E[tr[fid == f]])
    m = Ridge(alpha=alpha).fit(E[tr], resid)
    ftr, fap = pd.DataFrame({"emb_ridge": oof}), pd.DataFrame({"emb_ridge": m.predict(E[ap])})
    if n_pca:
        pca = PCA(n_components=n_pca, random_state=seed).fit(E[tr])
        ctr, cap = pca.transform(E[tr]), pca.transform(E[ap])
        for j in range(n_pca):
            ftr[f"emb_pc{j}"], fap[f"emb_pc{j}"] = ctr[:, j], cap[:, j]
    return ftr, fap


def build_mats2(pack, cfg, tr, va, seed):
    """run_improve.build_mats + round-2 add-ons. Returns Xtr, Xva, cat_idx, ytr, offset, sample_weight (None), info."""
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
        src = "old" if cfg["geo"] is True or cfg["geo"] == "no_level" else cfg["geo"]
        parts = [("new_fb", ""), ("old", "_old")] if src == "both" else [(src, "")]
        for s_, suf in parts:
            G = pack.geo[s_] if isinstance(pack.geo, dict) else pack.geo
            cols = ["lat", "lon", "dist_centre_km", "rot45_a", "rot45_b"] + ([] if cfg["geo"] == "no_level" else ["geo_level"])
            if cfg.get("extknn"):
                cols = cols + [c for c in G.columns if c.startswith("extknn")]
            gtr, gva = G.iloc[tr][cols].reset_index(drop=True), G.iloc[va][cols].reset_index(drop=True)
            if cfg.get("knn"):
                ktr, kva = knn_feature(G, z, pack.groups, tr, va, ks=tuple(cfg["knn"]), seed=seed)
                gtr, gva = pd.concat([gtr, ktr], axis=1), pd.concat([gva, kva], axis=1)
            add_tr.append(gtr.add_suffix(suf))
            add_va.append(gva.add_suffix(suf))
    if cfg.get("poster"):
        add_tr.append(pack.aux.iloc[tr][POSTER_COLS].reset_index(drop=True))
        add_va.append(pack.aux.iloc[va][POSTER_COLS].reset_index(drop=True))
    if cfg.get("emb"):
        col = "te_ward" if "te_ward" in Xtr else "te_district"
        resid = z[tr] - Xtr[col].values  # what the text should explain: log(price/m2) minus the location encoding
        etr, eva = emb_feature(pack.emb[cfg["emb"]], resid, pack.groups, tr, va, n_pca=cfg.get("emb_pca", 16), seed=seed)
        add_tr.append(etr)
        add_va.append(eva)
    if add_tr:
        Xtr = pd.concat([Xtr.reset_index(drop=True)] + add_tr, axis=1)
        Xva = pd.concat([Xva.reset_index(drop=True)] + add_va, axis=1)
    info["n_features"] = Xtr.shape[1]
    return Xtr, Xva, ci, ytr, off, None, info
