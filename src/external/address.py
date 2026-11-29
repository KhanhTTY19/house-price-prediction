"""Address harmonisation between OLD (63 provinces, district + ward) and NEW (34 provinces, ward only) formats.

Background (Resolution 202/2025/QH15, effective 12/06/2025; 2-level government from 01/07/2025):
    * 63 provinces were merged into 34;
    * the district level was abolished;
    * wards/communes were merged (many-to-one, but a few old wards were split).

What the data looks like:
    * our own crawl (Nhà Tốt, Alonhadat, 11/2026): NEW province + NEW ward, but we kept the OLD district
      (`district_old`) that the site still returns;
    * tinixai (06/2025-03/2026), s1 (2023-2024), Kaggle 2024, crawl_data (2022-2023): OLD province/district/ward,
      even for tinixai listings posted after 01/07/2025 (sites kept the old address structure).

Decision: the common spatial key is  province_new | district_old(normalised).
    * province: old -> new is a deterministic function (every old province belongs to exactly one new one),
      so it can be applied exactly (table below);
    * district: names did not change in the data (old district), so it only needs text normalisation;
    * ward: NOT used across eras, because old ward -> new ward is many-to-many (merges and splits) and no
      official machine-readable crosswalk is in the project; ward stays a within-era feature.
"""
import re
import unicodedata

import numpy as np
import pandas as pd

# new province -> list of old provinces merged into it (Resolution 202/2025/QH15)
NEW_TO_OLD = {
    # unchanged (11)
    "Hà Nội": ["Hà Nội"], "Huế": ["Thừa Thiên Huế"], "Lai Châu": ["Lai Châu"], "Điện Biên": ["Điện Biên"],
    "Sơn La": ["Sơn La"], "Lạng Sơn": ["Lạng Sơn"], "Quảng Ninh": ["Quảng Ninh"], "Thanh Hóa": ["Thanh Hóa"],
    "Nghệ An": ["Nghệ An"], "Hà Tĩnh": ["Hà Tĩnh"], "Cao Bằng": ["Cao Bằng"],
    # merged (23)
    "Tuyên Quang": ["Tuyên Quang", "Hà Giang"], "Lào Cai": ["Lào Cai", "Yên Bái"],
    "Thái Nguyên": ["Thái Nguyên", "Bắc Kạn"], "Phú Thọ": ["Phú Thọ", "Vĩnh Phúc", "Hòa Bình"],
    "Bắc Ninh": ["Bắc Ninh", "Bắc Giang"], "Hưng Yên": ["Hưng Yên", "Thái Bình"],
    "Hải Phòng": ["Hải Phòng", "Hải Dương"], "Ninh Bình": ["Ninh Bình", "Hà Nam", "Nam Định"],
    "Quảng Trị": ["Quảng Trị", "Quảng Bình"], "Đà Nẵng": ["Đà Nẵng", "Quảng Nam"],
    "Quảng Ngãi": ["Quảng Ngãi", "Kon Tum"], "Gia Lai": ["Gia Lai", "Bình Định"],
    "Khánh Hòa": ["Khánh Hòa", "Ninh Thuận"], "Lâm Đồng": ["Lâm Đồng", "Đắk Nông", "Bình Thuận"],
    "Đắk Lắk": ["Đắk Lắk", "Phú Yên"], "Hồ Chí Minh": ["Hồ Chí Minh", "Bình Dương", "Bà Rịa - Vũng Tàu"],
    "Đồng Nai": ["Đồng Nai", "Bình Phước"], "Tây Ninh": ["Tây Ninh", "Long An"],
    "Cần Thơ": ["Cần Thơ", "Sóc Trăng", "Hậu Giang"], "Vĩnh Long": ["Vĩnh Long", "Bến Tre", "Trà Vinh"],
    "Đồng Tháp": ["Đồng Tháp", "Tiền Giang"], "An Giang": ["An Giang", "Kiên Giang"],
    "Cà Mau": ["Cà Mau", "Bạc Liêu"],
}
assert len(NEW_TO_OLD) == 34 and sum(len(v) for v in NEW_TO_OLD.values()) == 63


def ascii_key(text):
    """lower-case, no accents, only [a-z0-9 ] — used for matching only, never for display."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = unicodedata.normalize("NFD", str(text).replace("Đ", "D").replace("đ", "d"))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn").lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s)).strip()


_OLD_KEY_TO_NEW = {}
for new, olds in NEW_TO_OLD.items():
    for o in olds:
        _OLD_KEY_TO_NEW[ascii_key(o)] = new
    _OLD_KEY_TO_NEW[ascii_key(new)] = new
for alias, new in {
    "tphcm": "Hồ Chí Minh", "tp hcm": "Hồ Chí Minh", "tp ho chi minh": "Hồ Chí Minh", "sai gon": "Hồ Chí Minh",
    "thanh pho ho chi minh": "Hồ Chí Minh", "hcm": "Hồ Chí Minh", "ba ria vung tau": "Hồ Chí Minh",
    "vung tau": "Hồ Chí Minh", "thua thien hue": "Huế", "tp hue": "Huế", "tp ha noi": "Hà Nội", "hn": "Hà Nội",
    "tp da nang": "Đà Nẵng", "tp hai phong": "Hải Phòng", "tp can tho": "Cần Thơ",
}.items():
    _OLD_KEY_TO_NEW[alias] = new


def province_new(name):
    """Any old/new province spelling -> NEW province name (NaN when unknown)."""
    return _OLD_KEY_TO_NEW.get(ascii_key(name), np.nan)


_DIST_PREFIX = re.compile(r"^(thanh pho|tp|thi xa|tx|quan|q|huyen|h|thi tran|tt)\s+", re.I)


def district_core(name):
    """'Quận 12' / 'Q.12' / '12' -> '12';  'Thành phố Thủ Đức' / 'TP Thủ Đức' / 'Thủ Đức' -> 'thu duc'."""
    k = ascii_key(name)
    if not k:
        return np.nan
    for _ in range(2):
        k2 = _DIST_PREFIX.sub("", k)
        if k2 == k or not k2:
            break
        k = k2
    return k


# District-level reform BEFORE 2025: on 01/01/2021 Quận 2, Quận 9 and Quận Thủ Đức were merged into
# Thành phố Thủ Đức (TP.HCM). Nhà Tốt (our crawl) already reports 'Thành phố Thủ Đức', older sources report the
# three old districts -> map them to one key so the same place has the same key in every era.
_THU_DUC_OLD = {"2", "9", "thu duc"}


def spatial_key(prov, dist):
    """Common spatial key = NEW province | district core (+ Thủ Đức reform)."""
    p = province_new(prov)
    k = ascii_key(dist)
    if "thu duc" in k:          # 'TP. Thủ Đức - Quận 2' etc.
        d = "thu duc"
    else:
        d = district_core(dist)
    if isinstance(p, float) or isinstance(d, float):
        return np.nan
    if p == "Hồ Chí Minh" and d in _THU_DUC_OLD:
        d = "thu duc"
    return f"{p}|{d}"


_DIST_PART = re.compile(r"^\s*(Quận|Q\.|Huyện|H\.|Thị xã|TX\.?|Thành phố|TP\.?|Tp\.?)\s*\S", re.I)
_WARD_PART = re.compile(r"^\s*(Phường|P\.|Xã|X\.|Thị trấn|TT\.?)\s*\S", re.I)


def split_address_prefixed(addr):
    """'Đường X, Phường Y, Quận Z, Hồ Chí Minh' (also abbreviated, duplicated) -> (province, district, ward)."""
    if addr is None or (isinstance(addr, float) and np.isnan(addr)):
        return (np.nan, np.nan, np.nan)
    parts = [p.strip().strip(".").strip() for p in str(addr).split(",") if p.strip().strip(".")]
    if not parts:
        return (np.nan, np.nan, np.nan)
    prov = parts[-1]
    rest = parts[:-1]
    dist = next((p for p in reversed(rest) if _DIST_PART.match(p)), np.nan)
    ward_idx = next((i for i in range(len(rest) - 1, -1, -1) if _WARD_PART.match(rest[i])), None)
    ward = rest[ward_idx] if ward_idx is not None else np.nan
    # fallback: district written WITHOUT prefix ('Phường Trung Hòa, Cầu Giấy, Hà Nội'):
    # it is the part right after the ward, if that part is not a ward/street itself
    if isinstance(dist, float) and ward_idx is not None and ward_idx + 1 < len(rest):
        cand = rest[ward_idx + 1]
        if not _WARD_PART.match(cand):
            dist = cand
    return (prov, dist, ward)


def split_address_plain(addr):
    """Kaggle 2024 style: '..., <ward>, <district>, <province>' with no prefixes on district."""
    if addr is None or (isinstance(addr, float) and np.isnan(addr)):
        return (np.nan, np.nan, np.nan)
    parts = [p.strip().rstrip(".") for p in str(addr).split(",") if p.strip()]
    if len(parts) < 3:
        return (parts[-1] if parts else np.nan, np.nan, np.nan)
    return (parts[-1], parts[-2], parts[-3])
