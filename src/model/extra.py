"""Feature matrices of the final pipeline S2 for one fold, and the tables they join.

build_mats(pack, cfg, tr, va, seed) returns the train / apply matrices, in this column order:
  structured   base_table: numbers, missing indicators, regex text flags txt_*, 8 categorical codes (features.CATS)
  te_*         target encoding of province / district / ward / street / street_d (out-of-fold for the train rows)
  txt_svd*     TF-IDF + TruncatedSVD(20) of the price-masked title + description, fitted on the train rows
  ext_*        cfg["ext"]: "all" = external price prior (medians of the external listings by street / district,
               ext_prior.csv); "all_model" = prior + transfer model (LightGBM on the external listings, ext_model.csv).
               Both are built from external prices only (src/model/tables), so they are a plain row-wise join.
  coordinates  cfg["geo"]: lat, lon, dist_centre_km, rot45_a, rot45_b, geo_level. "old" = coordinates BUILT from the
               address (street centroids from Nominatim / OSM / external listings, else ward centroid); "new" = the
               listing's own coordinates (data version 2), used only as the control B_own.
"""
import gzip
import hashlib
import os

import numpy as np
import pandas as pd

from .data import PROC, ROOT
from .features import FeatureBuilder
from .text_model import TextFeature

EXT = os.path.join(ROOT, "data", "external")
EARTH_KM = 6371.0
CENTRES = {"Hồ Chí Minh": (10.7798, 106.6990), "Hà Nội": (21.0287, 105.8524), "Đà Nẵng": (16.0678, 108.2208),
           "Hải Phòng": (20.8449, 106.6881), "Cần Thơ": (10.0452, 105.7469), "Khánh Hòa": (12.2388, 109.1967)}
GEO_SOURCES = ["old", "new"]
GEO_COLS = ["lat", "lon", "geo_level", "geo_src"]
COORD_COLS = ["lat", "lon", "dist_centre_km", "rot45_a", "rot45_b", "geo_level"]
PRIOR, TRANSFER = "ext_prior.csv", "ext_model.csv"
# the accepted transfer model (LightGBM, trained on the external listings only; src/model/tables/external_model.py). The
# text file is 70 MB and not on Git; its deterministic gzip copy ext_model.txt.gz is (25 MB). Checksums of the whole
# accepted no-shift set: data/processed/ext_model_artifacts.sha256.
BOOSTER = os.path.join(PROC, "ext_model.txt")
# files read when a new listing is scored (predictor.py), by configuration block
SERVING_GEO = ("geocode_streets.csv", "osm_streets.csv", "street_coords_ext.csv", "geocode_wards.csv")
SERVING_PRIOR = ("ext_prior_district.csv", "ext_prior_street.csv", "ext_prior_district_front.csv", "ext_prior_street_front.csv")
SERVING_TRANSFER = ("ext_model_te_district.csv", "ext_model_te_street.csv", "ext_model_meta.json")


class Pack:
    """Everything a worker needs to build one fold's matrices (all rows of the data set it was made from).
    geo: {source: coordinate table} or None; ext: external table aligned to the rows or None."""

    def __init__(self, X, keys, y, groups, txt, texts, ext=None, geo=None):
        self.X, self.keys, self.y, self.groups, self.txt, self.texts = X, keys, y, groups, txt, texts
        self.ext, self.geo = ext, geo


# ---- external tables -------------------------------------------------------------------------------------------
def load_ext(d, folder=PROC, transfer=True):
    """External prior (+ transfer prediction) aligned to the rows of d. The prior table is always required; the
    transfer table only when transfer=True, and then complete. Both must cover every listing_uid of d once."""
    def read(name):
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"required lookup table missing: {path}")
        t = pd.read_csv(path)
        if t.listing_uid.duplicated().any():
            raise ValueError(f"{path}: duplicated listing_uid")
        missing = ~pd.Index(d.listing_uid).isin(t.listing_uid)
        if missing.any():
            raise ValueError(f"{path}: {int(missing.sum())} listing_uid missing")
        return t.set_index("listing_uid")

    t = read(PRIOR)
    if transfer:
        t = t.join(read(TRANSFER), how="left")
    t = t.reindex(d.listing_uid.values)
    if transfer and not np.isfinite(t[["ext_model_z", "ext_model_price_log"]].values).all():
        raise ValueError(f"{folder}: transfer prediction missing for some rows")
    return t.reset_index(drop=True)


def sha256(path):
    """SHA-256 of a file, or None when it does not exist."""
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def booster_text(path=BOOSTER):
    """Bytes of the transfer model's LightGBM text: ext_model.txt, else its gzip copy ext_model.txt.gz."""
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return fh.read()
    if os.path.exists(path + ".gz"):
        with gzip.open(path + ".gz", "rb") as fh:
            return fh.read()
    raise FileNotFoundError(f"transfer model missing: {path} or {path}.gz (see README, section 7)")


def serving_lookups(cfg):
    """SHA-256 of every lookup file the predictor uses for a new listing under cfg (key: path from the project root;
    the booster: hash of its text, whichever of ext_model.txt / .gz is present). None = file missing."""
    files = []
    if cfg.get("geo") == "old":
        files += [os.path.join(EXT, f) for f in SERVING_GEO]
    if cfg.get("ext"):
        files += [os.path.join(PROC, f) for f in SERVING_PRIOR]
    if cfg.get("ext") == "all_model":
        files += [os.path.join(PROC, f) for f in SERVING_TRANSFER]
    out = {os.path.relpath(f, ROOT): sha256(f) for f in files}
    if cfg.get("ext") == "all_model":
        try:
            out[os.path.relpath(BOOSTER, ROOT)] = hashlib.sha256(booster_text()).hexdigest()
        except FileNotFoundError:
            out[os.path.relpath(BOOSTER, ROOT)] = None
    return out


# ---- coordinates -------------------------------------------------------------------------------------------------
def _combo_key(df):
    return (df.province.astype(str) + "|" + df.district_old.astype(str) + "|" + df.ward.fillna("").astype(str)
            + "|" + df.street.fillna("").astype(str))


def old_coords(d):
    """Coordinates BUILT from the ADDRESS (round 2), several sources, best available first:
    0 street (Nominatim or OSM extract within 4 km of the ward centroid), 1 street, less sure (OSM segment within
    12 km, or external-listing street centroid, data/external/street_coords_ext.csv), 2 ward centroid, 3 district,
    4 province, 5 none."""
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


def own_coords(d):
    """The listing's own coordinates (data version 2, src/clean/add_extra_fields.py); the control "B_own" of the
    coordinate comparison. Levels: 0 = Nhà Tốt point tied to an OpenStreetMap object or an Alonhadat geocode verified
    within 2 km of Nhà Tốt points on the same street; 1 = Nhà Tốt point without an OSM object (often shared by many
    listings); 3 = Alonhadat geocode only checked against the district (`district_plausible`); 5 = none."""
    n = len(d)
    lat = pd.to_numeric(d["latitude"], errors="coerce").values if "latitude" in d else np.full(n, np.nan)
    lon = pd.to_numeric(d["longitude"], errors="coerce").values if "longitude" in d else np.full(n, np.nan)
    q = d["geo_quality"].fillna("").astype(str).values if "geo_quality" in d else np.array([""] * n)
    has_osm = d["osm_id"].notna().values if "osm_id" in d else np.zeros(n, bool)
    level = np.select([q == "api", q == "street_verified", q == "district_plausible"], [np.where(has_osm, 0, 1), 0, 3], 5)
    keep = np.isfinite(lat) & np.isfinite(lon) & (level < 5)
    out = pd.DataFrame({"lat": np.where(keep, lat, np.nan), "lon": np.where(keep, lon, np.nan),
                        "geo_level": np.where(keep, level, 5).astype(int),
                        "geo_src": np.where(keep, np.char.add("own_", q.astype(str)), "none").astype(object)})
    out.attrs["sources"] = {f"own_{k}": int(((q == k) & keep).sum()) for k in ("api", "street_verified", "district_plausible")}
    return out


def load_geo(d, centres=None, source="old"):
    """Coordinate table of one source ("old" built, "new" own) plus the derived columns. `centres`: province ->
    (lat, lon) used for the distance feature, computed from the rows when not given."""
    if source == "old":
        out = old_coords(d)
    elif source == "new":
        out = own_coords(d)
    else:
        raise ValueError(f"unknown coordinate source {source}")
    out["geo_level"] = out.geo_level.astype(int)
    return finish_geo(out, d, centres)


def load_geo_sources(d, sources, centres=None):
    """{source: coordinate table} for the requested sources."""
    return {s: load_geo(d, centres, s) for s in GEO_SOURCES if s in set(sources)}


def finish_geo(out, d, centres=None):
    """Derived columns from lat / lon: distance to the city centre and the two 45-degree rotated axes."""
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
    return out


def haversine(lat1, lon1, lat2, lon2):
    a, b, c, e = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((e - b) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(h))


# ---- one fold ----------------------------------------------------------------------------------------------------
def check_cfg(cfg):
    """The feature configurations this code builds (config/s2.json and the steps A, B, B_own, C = S4, D = S2).
    `native: false` and `ridge_fix: true` are recorded in the accepted runs' manifests; they select nothing here."""
    if cfg.get("text") not in (None, "svd") or cfg.get("target", "price") != "price" or cfg.get("native", False):
        raise ValueError(f"unsupported feature configuration {cfg}")
    if cfg.get("geo") not in (None, "old", "new") or cfg.get("ext") not in (None, "all", "all_model"):
        raise ValueError(f"geo must be None, 'old' or 'new', ext None, 'all' or 'all_model': {cfg}")


def build_mats(pack, cfg, tr, va, seed, keep_state=False):
    """Returns Xtr, Xva, cat_idx, ytr, offset (zeros: the target is log price), info. keep_state=True (final model)
    adds info["te_tables"] (target encoding fitted on all train rows) and info["text"]["vec" / "svd"] (the fitted
    TF-IDF vectoriser and SVD): the exact objects that produced Xva."""
    check_cfg(cfg)
    fb = FeatureBuilder(pack.X, pack.keys, pack.y, pack.groups, te_levels=cfg["te_levels"],
                        te_smooth=cfg.get("te_smooth", 10.0))
    Xtr, Xva, ci, info = fb.build(tr, va, seed, keep=keep_state)
    add_tr, add_va = [], []
    if cfg.get("text") == "svd":
        ctr, cap, info["text"] = TextFeature(pack.texts, n_svd=20, seed=seed).build(tr, va, keep=keep_state)
        add_tr.append(ctr)
        add_va.append(cap)
    if cfg.get("ext"):
        cols = [c for c in pack.ext.columns if c.startswith("ext_") and (cfg["ext"] == "all_model" or not c.startswith("ext_model"))]
        add_tr.append(pack.ext.iloc[tr][cols].reset_index(drop=True))
        add_va.append(pack.ext.iloc[va][cols].reset_index(drop=True))
    if cfg.get("geo"):
        G = pack.geo[cfg["geo"]]
        add_tr.append(G.iloc[tr][COORD_COLS].reset_index(drop=True))
        add_va.append(G.iloc[va][COORD_COLS].reset_index(drop=True))
    if add_tr:
        Xtr = pd.concat([Xtr.reset_index(drop=True)] + add_tr, axis=1)
        Xva = pd.concat([Xva.reset_index(drop=True)] + add_va, axis=1)
    info["n_features"] = Xtr.shape[1]
    return Xtr, Xva, ci, pack.y[tr], np.zeros(len(va)), info
