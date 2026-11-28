"""Information extraction from listing title + description (free text).

Two kinds of output
-------------------
1. *Fill fields* – numeric facts that exist in the structured form but are often
   left empty by the seller (width/length, bedrooms, toilets, road width).  We only
   use the text when the structured value is missing, and every filled field is
   recorded in the column ``filled_from_text``.
2. *Text flags* (prefix ``txt_``) – binary indicators computed the SAME way for
   both sources (so they are comparable after the merge), plus the monthly rental
   income mentioned in the text.

Everything works on ``norm_text`` (lower-case, NFC, new tone placement).
"""
import re

import numpy as np
import pandas as pd

from .common import norm_text

# Listings often paste "similar houses for sale" after the real description.
# Facts after these markers belong to OTHER houses -> cut the text there.
_CUT_MARKERS = re.compile(
    r"(?:một số căn|một vài căn|các căn|căn tương tự|cùng phân khúc|xem thêm|"
    r"căn khác|sản phẩm khác|danh sách|bảng hàng)"
)


def prepare_text(title, desc):
    t = norm_text(f"{title if pd.notna(title) else ''} . {desc if pd.notna(desc) else ''}")
    m = _CUT_MARKERS.search(t)
    return t[: m.start()] if m and m.start() > 80 else t


# ---------------------------------------------------------------------------
# 1. Fill fields
# ---------------------------------------------------------------------------
_NUM = r"(\d{1,3}(?:[.,]\d{1,2})?)"
_DIM_RE = re.compile(rf"(?<![\d.,x×*/]){_NUM}\s*m?\s*[x×*]\s*{_NUM}\s*m?(?![\d]|\s*[x×*]\s*\d)")


def _f(s):
    return float(s.replace(",", "."))


def extract_dims(text, area=np.nan):
    """First 'a x b' pattern (e.g. '4x22m', '5m × 18m').  Accepted only if
    a*b is within [0.6, 1.6] x the land area (when the area is known); this
    rejects '2x' room counts, phone fragments and sizes of other houses."""
    for m in _DIM_RE.finditer(text):
        a, b = _f(m.group(1)), _f(m.group(2))
        if not (1.5 <= min(a, b) <= 40 and 3 <= max(a, b) <= 120):
            continue
        if pd.notna(area) and not (0.6 <= a * b / area <= 1.6):
            continue
        if pd.isna(area):
            continue  # no way to validate -> do not trust
        return a, b  # convention 'ngang x dài' = width x length
    return (np.nan, np.nan)


_BED_RE = re.compile(r"(?<![\d/])(\d{1,2})\s*(?:pn|phòng ngủ|phòng ngu|ngủ)\b")
_WC_RE = re.compile(r"(?<![\d/])(\d{1,2})\s*(?:wc|toilet|nhà vệ sinh|phòng vệ sinh|vệ sinh|nvs|phòng tắm)\b")


def extract_bedrooms(text):
    m = _BED_RE.search(text)
    v = float(m.group(1)) if m else np.nan
    return v if 1 <= v <= 20 else np.nan


def extract_toilets(text):
    m = _WC_RE.search(text)
    v = float(m.group(1)) if m else np.nan
    return v if 1 <= v <= 12 else np.nan


# "đường 5m", "hẻm xe hơi 6m", "đường trước nhà 5m5", "hẻm rộng 3,5m"
_ROAD_RE = re.compile(
    r"(?:đường|hẻm|ngõ|lộ giới|ngách|kiệt)\s+"
    r"(?:(?:xe hơi|ô tô|oto|ôtô|ba gác|xe tải|rộng|rộng khoảng|trước nhà|thông|bê tông|nhựa|trải nhựa|vào|"
    r"hiện hữu|nội bộ|chính|lớn|vỉa hè|ngang|khoảng|chừng|tầm)\s+){0,3}"
    r"(\d{1,2}(?:[.,]\d)?)\s*m(\d)?(?![a-zê²])"
)


def extract_road_width(text):
    for m in _ROAD_RE.finditer(text):
        v = _f(m.group(1))
        if m.group(2) and "," not in m.group(1) and "." not in m.group(1):
            v = v + int(m.group(2)) / 10  # '5m5' -> 5.5
        if 1 <= v <= 60:
            return v
    return np.nan


# ---------------------------------------------------------------------------
# 2. Rental income  (strong price signal: price ~ income x yield)
# ---------------------------------------------------------------------------
_RENT_RE = re.compile(
    r"(?:cho thuê|hđt|hdt|thu nhập|doanh thu|dòng tiền|thu về|đang thuê|hợp đồng thuê)"
    r"[^\d\n]{0,25}?(\d{1,3}(?:[.,]\d{1,2})?)\s*(tr|triệu|trđ|củ)"
    r"(?:\s*/?\s*(tháng|th\b|năm))?"
)


def extract_rent(text):
    """Monthly rental income in VND (NaN if not mentioned or implausible)."""
    for m in _RENT_RE.finditer(text):
        v = _f(m.group(1)) * 1e6
        if m.group(3) == "năm":
            v /= 12
        if 1e6 <= v <= 1e9:
            return v
    return np.nan


# ---------------------------------------------------------------------------
# 3. Binary keyword flags
# Only flags with a measurable price signal are kept. A ridge model of log(price/m2) on
# province + property type + log(area) + source has R2 = 0.448; adding the 32 candidate flags gives
# 0.561. 9 flags with |t| < 4 on the residual were removed: near_hospital, near_transport_hub,
# garage, new_house, garden, has_red_book, owner_direct, old_house, planning_issue.
# ---------------------------------------------------------------------------
_PROX = (r"(?:gần|sát|cạnh|kề|ngay|đối diện|cách|bên cạnh|liền kề|xung quanh|giáp|tiếp giáp|view|"
         r"trung tâm|vài bước|bước ra|đi bộ)")


def _near(words):
    return rf"{_PROX}\W+(?:[\w/.]+\W+){{0,4}}?(?:{words})"


FLAG_PATTERNS = {
    # ---- location: proximity to amenities ("gần X") -----------------------
    "txt_near_market": _near(r"chợ"),
    "txt_near_supermarket_mall": _near(r"siêu thị|vincom|aeon|lotte|bigc|big c|coopmart|co\.?opmart|winmart|"
                                       r"trung tâm thương mại|ttth?m\b|mall|go!|emart"),
    "txt_near_school": _near(r"trường|đại học|\bđh\b|mầm non|cấp [123]|tiểu học|thcs|thpt|học viện|học"),
    "txt_near_park": _near(r"công viên|vườn hoa|\bhồ (?!bơi|cá)|khu vui chơi|cv\b|quảng trường"),
    "txt_near_water": _near(r"biển|bãi biển|sông|kênh|rạch|bờ kè|vịnh|hồ tây"),
    "txt_near_highway": _near(r"quốc lộ|\bql ?\d+|cao tốc|vành đai|đại lộ|xa lộ|đường lớn|mặt tiền đường|mặt phố"),
    "txt_near_center": _near(r"trung tâm(?! thương mại)|quận 1\b|\bq1\b|phố cổ|hồ gươm|hoàn kiếm|bến thành"),
    "txt_near_industrial_zone": _near(r"khu công nghiệp|\bkcn\b|khu chế xuất|\bkcx\b"),
    # ---- property attributes ----------------------------------------------
    "txt_car_access": r"hẻm xe hơi|hẻm ô tô|hẻm oto|hẻm ôtô|ngõ ô tô|ngõ oto|(?:ô tô|oto|ôtô|xe hơi|xe tải) (?:vào|đỗ|đậu|tránh|đi|quay đầu)|"
                      r"đường ô tô|đường oto|ô tô tận|ô tô đỗ|xe hơi tận",
    "txt_corner_lot": r"căn góc|lô góc|nhà góc|góc 2 mặt|(?:2|hai) mặt tiền|(?:2|hai) mt\b|2mt\b|(?:2|hai) mặt (?:thoáng|đường)",
    "txt_furnished": r"full nội thất|nội thất (?:đầy đủ|cao cấp|xịn|full|đẹp)|(?:đầy đủ|tặng|bao|để lại|kèm) (?:toàn bộ |full )?nội thất",
    "txt_elevator": r"thang máy",
    "txt_pool": r"hồ bơi|bể bơi",
    "txt_rooftop": r"sân thượng|sân thương|rooftop",
    "txt_business": r"kinh doanh|buôn bán|mở (?:quán|cửa hàng|spa|tiệm|văn phòng)|làm văn phòng|showroom|cafe|café|mặt bằng",
    "txt_rented_out": r"đang cho thuê|đang thuê|hợp đồng thuê|\bhđt\b|\bhdt\b|dòng tiền|cho thuê (?:\d|ổn|full|ngay)",
    "txt_service_apartment": r"chdv|căn hộ dịch vụ|dãy trọ|nhà trọ|phòng trọ|khách sạn|homestay|\d+ phòng (?:cho thuê|trọ|khép kín)",
    # ---- legal ---------------------------------------------------------------
    "txt_completed_permit": r"hoàn công",
    "txt_bank_support": r"hỗ trợ (?:vay|ngân hàng)|vay (?:ngân hàng|bank)|ngân hàng (?:cho )?vay|ngân hàng hỗ trợ",
    # ---- seller behaviour / condition (affects asking price) -------------------
    "txt_urgent_sale": r"bán gấp|cần bán gấp|bán nhanh|ngộp|kẹt tiền|cần tiền|bán lỗ|cắt lỗ|giảm sâu|hạ giá|bán rẻ|giá rẻ|giảm giá",
    "txt_negotiable": r"thương lượng|\btl\b|thỏa thuận|còn bớt|bớt lộc|chốt nhanh|fix",
    "txt_wide_back": r"nở hậu",
    "txt_alley_through": r"hẻm thông|ngõ thông|thông (?:ra|sang|qua)|hẻm 2 đầu|2 đầu|nhiều lối",
}
_COMPILED = {k: re.compile(v) for k, v in FLAG_PATTERNS.items()}
_PLANNING_BAD = re.compile(r"quy hoạch|lộ giới|giải tỏa|tranh chấp|dính (?:quy|lộ)")
_PLANNING_NEG = re.compile(r"(?:không|ko|chưa|hok|k)\s+(?:bị\s+|dính\s+|vướng\s+)?(?:quy hoạch|lộ giới|giải tỏa|tranh chấp)")


def planning_issue(text):
    return int(bool(_PLANNING_BAD.search(_PLANNING_NEG.sub(" ", text))))


def extract_flags(texts):
    """DataFrame of 0/1 flags (one column per FLAG_PATTERNS key + planning issue)."""
    out = {k: texts.map(lambda t, p=p: int(bool(p.search(t)))) for k, p in _COMPILED.items()}
    return pd.DataFrame(out, index=texts.index)


# phrases "gần/sát/cạnh X" -> which landmarks are mentioned most?  (used in the notebook)
_NEAR_PHRASE = re.compile(r"(?:gần|sát|cạnh|kề|đối diện|bên cạnh|giáp)\s+(?:ngay\s+)?([^,.;:+\n|!()\-–]{3,28})")


def landmark_phrases(texts, top=40):
    s = texts.str.extractall(_NEAR_PHRASE)[0].str.strip()
    s = s.str.replace(r"\s+(?:chỉ|chưa|khoảng|tầm|\d).*$", "", regex=True)
    return s.value_counts().head(top)
