"""Shared helpers used by BOTH cleaning notebooks (alonhadat + nhatot).

Why a shared module?
    The two sources must end up with exactly the same schema and the same
    conventions (units, category names, address format).  Writing the parsing
    logic once guarantees that and makes the pipeline easy to explain.
"""
import re
import unicodedata

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Vietnamese text normalisation
# ---------------------------------------------------------------------------
_TONE_NEW = {
    "o": {**dict(zip("àáảãạ", "òóỏõọ")), **dict(zip("èéẻẽẹ", "òóỏõọ"))},
    "u": dict(zip("ỳýỷỹỵ", "ùúủũụ")),
}
_TONE_RE = re.compile(r"([oOuU])([àáảãạèéẻẽẹỳýỷỹỵÀÁẢÃẠÈÉẺẼẸỲÝỶỸỴ])(?!\w)")


def _tone_sub(m):
    base, t = m.group(1), m.group(2)
    s = m.string
    # "quý", "quỳ" keep their tone on y (qu- is an initial consonant)
    if base.lower() == "u" and m.start() > 0 and s[m.start() - 1] in "qQ":
        return m.group(0)
    tl = t.lower()
    table = _TONE_NEW[base.lower()]
    if tl not in table:  # e.g. "uè": leave untouched
        return m.group(0)
    new_base = table[tl]
    plain = {"a": "a", "e": "e", "y": "y"}[
        "a" if tl in "àáảãạ" else ("e" if tl in "èéẻẽẹ" else "y")
    ]
    if base.isupper():
        new_base = new_base.upper()
    if t.isupper():
        plain = plain.upper()
    return new_base + plain


def fix_vi_tone(text):
    """Old tone placement -> new one: hoà->hòa, Hoà->Hòa, thuý->thúy (word end only).
    'Hoàng', 'Huỳnh', 'quý' are left unchanged."""
    return _TONE_RE.sub(_tone_sub, text)


def nfc(text):
    text = unicodedata.normalize("NFC", str(text))
    # U+00D0/U+00F0 (Eth) look like Đ/đ but are different characters
    return text.replace("Ð", "Đ").replace("ð", "đ")


def norm_place(text):
    """Normalise a place name (keep capitalisation, fix unicode + tone, trim)."""
    if pd.isna(text):
        return np.nan
    t = fix_vi_tone(nfc(text))
    t = re.sub(r"\s+", " ", t).strip(" ,.-")
    return t if t else np.nan


def norm_text(text):
    """Lower-case, unicode/tone-normalised text used for keyword matching."""
    if pd.isna(text):
        return ""
    t = fix_vi_tone(nfc(text)).lower()
    return re.sub(r"\s+", " ", t).strip()


_PHONE_RE = re.compile(r"(?<!\d)(?:\+?84|0)(?:[\s.\-]?\d){8,10}(?!\d)")


def mask_phone(text):
    """Replace phone numbers by [PHONE] (personal data, useless for modelling)."""
    if pd.isna(text):
        return text
    return _PHONE_RE.sub("[PHONE]", str(text))


# ---------------------------------------------------------------------------
# 2. Administrative units
# ---------------------------------------------------------------------------
def norm_province(text):
    """'TP Hồ Chí Minh' / 'Tp Hồ Chí Minh' / 'Hồ Chí Minh' -> 'Hồ Chí Minh'."""
    t = norm_place(text)
    if pd.isna(t):
        return t
    return re.sub(r"^(?:tp\.?|thành phố|tỉnh)\s+", "", t, flags=re.I)


def clean_street(text):
    """Street name without 'Đường', house number or alley prefix, Title Case."""
    t = norm_place(text)
    if pd.isna(t):
        return t
    t = re.sub(r"^(?:mặt\s+)?(?:hẻm|ngõ|kiệt|ngách)\s+(?:\d[\d/a-zA-Z]*\s+)?(?=\S)", "", t, flags=re.I)
    t = re.sub(r"^(?:đường|phố|đ\.)\s+", "", t, flags=re.I)
    t = re.sub(r"^\d+[a-zA-Z]?(?:/\d+[a-zA-Z]?)*\s+(?=[^\W\d])", "", t)  # leading house number
    t = t.strip(" ,.-")
    if len(t) < 2 or re.fullmatch(r"[\d\W]+", t):  # '', '0372-...', ...
        return np.nan
    return t.title()


def split_alonhadat_address(addr):
    """'48, Đường Lê Thánh Tôn, Phường Sài Gòn, Hồ Chí Minh'
    -> (street, ward, province).  The last 2 parts are always ward + province,
    the street is the part right before them."""
    if pd.isna(addr):
        return (np.nan, np.nan, np.nan)
    parts = [p.strip() for p in str(addr).split(",") if p.strip()]
    if len(parts) < 3:
        return (np.nan, parts[-2] if len(parts) == 2 else np.nan, parts[-1] if parts else np.nan)
    return parts[-3], parts[-2], parts[-1]


# ---------------------------------------------------------------------------
# 3. Number parsers
# ---------------------------------------------------------------------------
def _to_float(s):
    return float(str(s).replace(",", "."))


def parse_area(s):
    """'125 m²' -> 125.0"""
    if pd.isna(s):
        return np.nan
    m = re.search(r"(\d+(?:[.,]\d+)?)", str(s))
    return _to_float(m.group(1)) if m else np.nan


def parse_meters(s):
    """Strict parser for '5m', '4,5m', '10,m' -> float; anything else ('---',
    '3,5/6m', '4m5m', '17mm') -> NaN (ambiguous typo, better missing than wrong)."""
    if pd.isna(s):
        return np.nan
    m = re.fullmatch(r"\s*(\d+)(?:[.,](\d*))?\s*m\s*", str(s))
    if not m:
        return np.nan
    return float(f"{m.group(1)}.{m.group(2) or 0}")


def parse_count(s):
    """'3' -> 3.0 ; '---' -> NaN"""
    if pd.isna(s):
        return np.nan
    m = re.fullmatch(r"\s*(\d+)\s*", str(s))
    return float(m.group(1)) if m else np.nan


def parse_check(s):
    """'check' -> 1 ; '---' / NaN -> <NA>  (checkbox fields of alonhadat).
    An un-ticked box means "not declared", not "confirmed absent": 7-18 % of un-ticked
    listings still mention the feature in the description (see notebook 04)."""
    ticked = s.astype(str).str.strip().str.lower() == "check"
    return pd.Series(np.where(ticked, 1, pd.NA), index=s.index, dtype="Int64")


CSV_FLOAT_FORMAT = "%.10g"   # 100.0 -> 100, 4.5 -> 4.5


def tidy_types(df):
    """Whole-number float columns -> nullable Int64 (no '.0' in the CSV)."""
    out = df.copy()
    for c in out.columns:
        s = out[c]
        if pd.api.types.is_float_dtype(s) or str(s.dtype) in ("Int64", "Int32"):
            nn = s.dropna()
            if len(nn) and (nn % 1 == 0).all():
                out[c] = s.round().astype("Int64")
    return out


def save_csv(df, path):
    tidy_types(df).to_csv(path, index=False, encoding="utf-8-sig", float_format=CSV_FLOAT_FORMAT)


def parse_price_alonhadat(gia, area):
    """Return (price_vnd, rule) from strings like '11,5 tỷ', '900 triệu',
    '117 triệu / m²', 'Thỏa thuận'.

    * 'x triệu / m²'  -> x * 1e6 * area           (price per m²)
    * 'x tỷ / m²'     -> treated as TOTAL price   (always a typo: nobody sells
                         land at billions per m²; e.g. '2,3 tỷ / m²' for 51 m²)
    * 'Thỏa thuận'    -> NaN (negotiable, no price)
    """
    if pd.isna(gia):
        return np.nan, "missing"
    m = re.fullmatch(r"\s*([\d.,]+)\s*(tỷ|triệu)\s*(/\s*m²)?\s*", str(gia).strip(), flags=re.I)
    if not m:
        return np.nan, "unparsable"
    value = _to_float(m.group(1).replace(".", "")) if m.group(1).count(".") > 1 else _to_float(m.group(1))
    unit = 1e9 if m.group(2).lower() == "tỷ" else 1e6
    per_m2 = bool(m.group(3))
    if per_m2 and unit == 1e9:
        return value * unit, "tỷ/m2-treated-as-total"
    if per_m2:
        return value * unit * area, "per_m2*area"
    return value * unit, "total"


# ---------------------------------------------------------------------------
# 4. Category harmonisation (values are English so EDA / plots are readable)
# ---------------------------------------------------------------------------
DIRECTIONS = {"đông", "tây", "nam", "bắc", "đông nam", "đông bắc", "tây nam", "tây bắc"}


def norm_direction(s):
    """'Hướng Đông Nam' / 'Đông Nam' -> 'Đông Nam' (Vietnamese kept as in the source)."""
    if pd.isna(s):
        return np.nan
    t = re.sub(r"^hướng\s+", "", norm_text(s))
    return t.title() if t in DIRECTIONS else np.nan


# Values keep the Vietnamese wording of the sources. Only synonyms are merged:
# 'Nhà mặt tiền' (alonhadat) = 'Nhà mặt phố, mặt tiền' (nhatot), etc.
PROPERTY_TYPE_VI = {
    "Nhà mặt phố, mặt tiền": "Nhà mặt phố, mặt tiền",
    "Nhà mặt tiền": "Nhà mặt phố, mặt tiền",
    "Nhà ngõ, hẻm": "Nhà ngõ, hẻm",
    "Nhà trong hẻm": "Nhà ngõ, hẻm",
    "Biệt thự, nhà liền kề": "Biệt thự, nhà liền kề",
    "Nhà biệt thự": "Biệt thự, nhà liền kề",
    "Nhà phố liền kề": "Biệt thự, nhà liền kề",
}

# legal status -> (label, ordinal level)  level: 3 best ... 0 worst
LEGAL = {
    # alonhadat
    "sổ hồng/ sổ đỏ": ("Sổ hồng/ Sổ đỏ", 3),
    "giấy tờ hợp lệ": ("Giấy tờ hợp lệ", 2),
    # nhatot
    "đã có sổ": ("Sổ hồng/ Sổ đỏ", 3),
    "đang chờ sổ": ("Đang chờ sổ", 2),
    "sổ chung / công chứng vi bằng": ("Sổ chung / công chứng vi bằng", 1),
    "giấy tờ viết tay": ("Giấy tờ viết tay", 1),
    "không có sổ": ("Không có sổ", 0),
}


def norm_legal(s):
    if pd.isna(s):
        return (np.nan, np.nan)
    return LEGAL.get(norm_text(s), (np.nan, np.nan))


# ---------------------------------------------------------------------------
# 5. Outlier helper + cleaning log
# ---------------------------------------------------------------------------
def iqr_bounds(x, k=3.0):
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


class CleaningLog:
    """Collects (step, rows_before, rows_after, note) so the report can quote exact numbers."""

    def __init__(self):
        self.rows = []

    def add(self, step, before, after, note=""):
        self.rows.append({"step": step, "rows_before": before, "rows_after": after,
                          "removed": before - after, "note": note})
        return pd.DataFrame(self.rows).tail(1)

    def table(self):
        return pd.DataFrame(self.rows)
