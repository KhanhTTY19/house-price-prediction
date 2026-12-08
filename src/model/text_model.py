"""Text features from title + description, fitted inside the fold.

Prices are masked before vectorising (a description often states the asking price). TF-IDF (1-2 grams) is fitted on
the train rows of the fold, and TruncatedSVD compresses it to 20 dense columns `txt_svd0..19` for the tree model.
"""
import re

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

# money: "5,2 tỷ", "5.2 ty", "950 triệu", "9tr5", "12 tỉ", "3,500,000,000", "3.5 billion", "giá: 5ty2"
# no bare "m" unit: "hẻm 4m", "mặt tiền 5 m", "4x15m" are sizes, not money (audit C-03); "m" counts as money only
# as a price per m2 ("120m/m2"). A price range "12-15 tỷ" / "12 đến 15 tỷ" is masked as a whole.
_RANGE = r"(?:(?<!\w)\d+(?:[.,]\d+)*\s*(?:-|–|—|~|đến|tới)\s*)?"  # lower bound not glued to a word ("60m2 - 5 tỷ")
_MONEY = re.compile(
    r"(" + _RANGE + r"\d+(?:[.,]\d+)*\s*(?:tỷ đồng|tỉ đồng|tỷ|ty|tỉ|ti|tỏi|toi|billion|bn|b)\b\s*\d{0,3}(?:\s*/\s*m(?:2|²))?"
    r"|" + _RANGE + r"\d+(?:[.,]\d+)*\s*(?:triệu|trieu|tr|củ|cu|million)\b\s*\d{0,3}(?:\s*/\s*m(?:2|²))?"
    r"|\d+(?:[.,]\d+)*\s*m\s*/\s*m(?:2|²)"
    r"|\d{1,3}(?:[.,]\d{3}){2,}\s*(?:(?:đồng|vnđ|vnd|đ|d)\b)?"
    r"|" + _RANGE + r"\d+\s*(?:tr|ty|tỷ)\d+)",
    re.IGNORECASE,
)
# a bare number after the word "giá" is a price ("giá 3,5", "giá: 5m"); after "còn / chỉ / bán" it is often a size or a
# count ("còn 4m", "còn 2 phòng"), so those words are left to the unit-based pattern above
_PRICE_WORDS = re.compile(r"(giá|gia|price)\s*(?:từ|tu|khoảng|khoang|chỉ|chi|còn|con)?\s*[:\-]?\s*\d[\d.,]*\s*\w*", re.IGNORECASE)
_NUM = re.compile(r"\d+")


def mask_prices(text):
    t = _MONEY.sub(" [MONEY] ", text)
    t = _PRICE_WORDS.sub(lambda m: m.group(1) + " [MONEY] ", t)
    return t


def prepare(df):
    """Lower-cased title + description with prices masked. Keeps other numbers (areas, floors) as tokens."""
    t = (df.title.fillna("").astype(str) + " . " + df.description.fillna("").astype(str)).str.lower()
    t = t.map(mask_prices)
    return t.map(lambda s: _NUM.sub(lambda m: m.group(0) if len(m.group(0)) <= 4 else " [NUM] ", s)).values


class TextFeature:
    """TF-IDF on the train rows -> TruncatedSVD(n_svd) components for train and apply rows."""

    def __init__(self, texts, n_svd=20, min_df=5, max_features=30000, seed=0):
        self.texts = np.asarray(texts, dtype=object)
        self.n_svd, self.min_df, self.max_features, self.seed = n_svd, min_df, max_features, seed

    def _vec(self):
        return TfidfVectorizer(ngram_range=(1, 2), min_df=self.min_df, max_features=self.max_features,
                               sublinear_tf=True, dtype=np.float32)

    def fit(self, tr):
        """Fitted (vectoriser, svd) on the rows tr."""
        v = self._vec()
        A = v.fit_transform(self.texts[np.asarray(tr)])
        return v, TruncatedSVD(self.n_svd, random_state=self.seed).fit(A)

    @staticmethod
    def transform(vec, svd, texts):
        S = svd.transform(vec.transform(np.asarray(texts, dtype=object)))
        return pd.DataFrame({f"txt_svd{j}": S[:, j] for j in range(S.shape[1])})

    def build(self, tr, ap, keep=False):
        """Returns (cols_tr DataFrame, cols_ap DataFrame, info). keep=True adds the fitted vectoriser and SVD to info
        (the final model stores them so that a new listing is transformed by exactly these objects)."""
        tr, ap = np.asarray(tr), np.asarray(ap)
        v = self._vec()
        A = v.fit_transform(self.texts[tr])
        B = v.transform(self.texts[ap])
        svd = TruncatedSVD(self.n_svd, random_state=self.seed).fit(A)
        S_tr, S_ap = svd.transform(A), svd.transform(B)
        ctr = pd.DataFrame({f"txt_svd{j}": S_tr[:, j] for j in range(self.n_svd)})
        cap = pd.DataFrame({f"txt_svd{j}": S_ap[:, j] for j in range(self.n_svd)})
        info = {"n_vocab": len(v.get_feature_names_out())}
        if keep:
            info.update(vec=v, svd=svd)
        return ctr, cap, info
