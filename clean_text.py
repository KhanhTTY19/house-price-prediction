"""Clean listing text and use it to fill missing structured fields.

Every extraction rule is first checked against ads that have both the field and the text;
a rule fills gaps only if it agrees with the field often enough (MIN_AGREEMENT).
Filled values get a *_from_text indicator. The output holds Chợ Tốt data: never publish it.
Usage: python clean_text.py
"""
import json
import re
import unicodedata

import numpy as np
import pandas as pd

from crawl_chotot import mask_phones

IN = "data/chotot_alonhadat_merged.csv"
OUT = "data/chotot_alonhadat_clean.csv"
REPORT = "data/text_cleaning_report.json"
MIN_AGREEMENT = 0.8

EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️‍]")
URL = re.compile(r"https?://\S+|www\.\S+|\S+\.(?:com|vn|net)(?:/\S*)?")
ZALO = re.compile(r"zalo\s*[:.\-]?\s*[\d .]{6,}")
NUMBER = r"\d+(?:[.,]\d+)?"
PRICE = re.compile(rf"{NUMBER}\s*(?:tỷ|tỉ(?!nh))[^\W\d_]*(?:\s*\d+)?|{NUMBER}\s*(?:tỷ|tỉ|ty|ti)(?:\s*\d+)?(?:x+|tl)?(?![^\W\d_])|{NUMBER}\s*(?:triệu|tr)(?![^\W\d_])")
# Independent check: any number directly followed by a price word, however it is written.
PRICE_LEFT = re.compile(r"\d\s*(?:tỷ|tỉ(?!nh)|triệu)")
# Expanded before extraction, so rules only need the long form.
ABBREVIATIONS = {
    r"\bhxh\b": "hẻm xe hơi", r"\bhxt\b": "hẻm xe tải", r"\bhẻm xh\b": "hẻm xe hơi",
    r"\bmtkd\b": "mặt tiền kinh doanh", r"\bmt\b": "mặt tiền", r"\bdt\b": "diện tích",
    r"\bdtsd\b": "diện tích sử dụng", r"\bpn\b": "phòng ngủ", r"\bwc\b": "toilet",
    r"\bshr\b": "sổ hồng riêng", r"\bsh\b": "sổ hồng", r"\bcc\b": "chính chủ", r"\btl\b": "thương lượng",
    r"\bbtct\b": "bê tông cốt thép", r"\bq\.?\s?(\d{1,2})\b": r"quận \1",
}
LEGAL_GROUPS = [("giấy tay / vi bằng", r"giấy tay|vi bằng"), ("sổ chung", r"sổ chung|chung sổ"),
                ("sổ hồng / sổ đỏ", r"sổ hồng|sổ đỏ|sổ riêng")]


def to_number(text):
    return float(text.replace(",", ".")) if isinstance(text, str) else np.nan


def clean(text):
    text = unicodedata.normalize("NFC", str(text or "")).lower()
    text = "".join(" " if unicodedata.category(ch) in ("So", "Sk", "Co", "Cs") else ch for ch in text)
    text = mask_phones(URL.sub(" ", EMOJI.sub(" ", text)))
    text = ZALO.sub("zalo [phone]", text)
    text = re.sub(r"([!?.,\-*=~_])\1+", r"\1", text)
    for pattern, replacement in ABBREVIATIONS.items():
        text = re.sub(pattern, replacement, text)
    return re.sub(r"\s+", " ", text).strip()


def floors_from(text):
    match = re.search(r"(\d{1,2})\s*tầng", text)
    if match:
        return float(match.group(1))
    match = re.search(r"trệt[^.]{0,30}?(\d{1,2})\s*lầu", text)
    if match:
        return float(match.group(1)) + 1
    if re.search(r"nhà cấp 4|nhà cấp bốn", text):
        return 1.0
    return np.nan


def width_from(text):
    match = re.search(rf"(?:ngang|mặt tiền)\s*(?:rộng\s*)?({NUMBER})\s*m\b", text)
    if match:
        return to_number(match.group(1))
    match = re.search(rf"\b({NUMBER})\s*m?\s*x\s*({NUMBER})\s*m?\b", text)
    return to_number(match.group(1)) if match else np.nan


def length_from(text):
    match = re.search(rf"\bdài\s*({NUMBER})\s*m\b", text)
    if match:
        return to_number(match.group(1))
    match = re.search(rf"\b({NUMBER})\s*m?\s*x\s*({NUMBER})\s*m?\b", text)
    return to_number(match.group(2)) if match else np.nan


def street_from(text):
    match = re.search(rf"(?:hẻm|đường|ngõ|kiệt|lộ giới)\s*(?:xe hơi\s*|xe tải\s*|trước nhà\s*)?(?:rộng\s*)?({NUMBER})\s*m\b", text)
    return to_number(match.group(1)) if match else np.nan


def legal_from(text):
    for label, pattern in LEGAL_GROUPS:
        if re.search(pattern, text):
            return label
    return np.nan


def check(field, extracted, tolerance):
    both = field.notna() & extracted.notna()
    if both.sum() == 0:
        return {"n_both": 0, "agreement": None}
    agree = (field[both] - extracted[both]).abs() <= tolerance
    return {"n_both": int(both.sum()), "agreement": round(float(agree.mean()), 3)}


def main():
    df = pd.read_csv(IN, dtype={"listing_id": str})
    raw_text = df["title"].fillna("") + " . " + df["description"].fillna("")
    df["text_clean"] = raw_text.map(clean)
    df["text_model"] = df["text_clean"].str.replace(PRICE, " [giá] ", regex=True).str.replace(r"\s+", " ", regex=True)

    report = {"price_stated_before": float(df["text_clean"].str.contains(PRICE_LEFT).mean()),
              "price_left_in_text_model": float(df["text_model"].str.contains(PRICE_LEFT).mean()),
              "symbols_left": float(df["text_clean"].map(lambda t: any(unicodedata.category(c) == "So" for c in t)).mean()),
              "rules": {}}
    extractions = {
        "floors": (df["text_clean"].map(floors_from), 0),
        "width_m": (df["text_clean"].map(width_from), 0.25),
        "length_m": (df["text_clean"].map(length_from), 0.5),
        "street_width_m": (df["text_clean"].map(street_from), 0.5),
    }
    for column, (extracted, tolerance) in extractions.items():
        result = check(df[column], extracted, tolerance)
        missing = df[column].isna()
        result["can_fill"] = int((missing & extracted.notna()).sum())
        result["used"] = bool(result["agreement"] is not None and result["agreement"] >= MIN_AGREEMENT)
        report["rules"][column] = result
        df[f"{column}_from_text"] = 0
        if result["used"]:
            fill = missing & extracted.notna()
            df.loc[fill, column] = extracted[fill]
            df.loc[fill, f"{column}_from_text"] = 1

    df["legal_group_text"] = df["text_clean"].map(legal_from)
    crosstab = pd.crosstab(df["legal_code"], df["legal_group_text"].fillna("không nhắc"))
    report["legal_code_vs_text"] = {str(k): v for k, v in crosstab.to_dict("index").items()}

    df.drop(columns=["description"]).to_csv(OUT, index=False)
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    print("missing after fill:", df[["floors", "width_m", "length_m", "street_width_m"]].isna().mean().round(3).to_dict())
    print(df["text_model"].sample(3, random_state=3).str[:160].tolist())


if __name__ == "__main__":
    main()
