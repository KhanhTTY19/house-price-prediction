"""C2 - text features from title + description, fitted inside the fold.

Prices are masked before vectorising (a description often states the asking price), then a TF-IDF + Ridge model
predicts the part of log(price/m2) that the location encoding does not explain. Its out-of-fold prediction is one
dense feature (`txt_ridge`) for the tree model; optionally TruncatedSVD components are added as well.
"""
import re

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from .data import group_folds

# money: "5,2 tỷ", "5.2 ty", "950 triệu", "9tr5", "12 tỉ", "3,500,000,000", "3.5 billion", "giá: 5ty2"
_MONEY = re.compile(
    r"(\d{1,3}(?:[.,]\d{1,3})*\s*(?:tỷ|ty|tỉ|ti|tỉ đồng|tỷ đồng|billion|bn|b)\b\s*\d{0,3}"
    r"|\d{1,3}(?:[.,]\d{1,3})*\s*(?:triệu|trieu|tr|million|m)\b\s*\d{0,3}"
    r"|\d{1,3}(?:[.,]\d{3}){2,}\s*(?:đ|d|vnd|vnđ|đồng)?"
    r"|\d+\s*(?:tr|ty|tỷ)\d+)",
    re.IGNORECASE,
)
_PRICE_WORDS = re.compile(r"(giá|gia|price|chỉ|chi|còn|con|bán|ban)\s*[:\-]?\s*\d[\d.,]*\s*\w*", re.IGNORECASE)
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
    def __init__(self, texts, groups, alpha=3.0, n_svd=0, min_df=5, max_features=30000, seed=0):
        self.texts, self.groups = np.asarray(texts, dtype=object), np.asarray(groups)
        self.alpha, self.n_svd, self.min_df, self.max_features, self.seed = alpha, n_svd, min_df, max_features, seed

    def _vec(self):
        return TfidfVectorizer(ngram_range=(1, 2), min_df=self.min_df, max_features=self.max_features,
                               sublinear_tf=True, dtype=np.float32)

    def _fit_pred(self, tr, r_tr, ap):
        v = self._vec()
        A = v.fit_transform(self.texts[tr])
        B = v.transform(self.texts[ap])
        m = Ridge(alpha=self.alpha).fit(A, r_tr)
        return m.predict(B), (A, B, v, m)

    def build(self, tr, ap, resid_tr, k=5):
        """resid_tr: target the text should explain, for the train rows (e.g. log ppm2 minus its ward encoding).
        Returns (cols_tr DataFrame, cols_ap DataFrame, info)."""
        tr, ap = np.asarray(tr), np.asarray(ap)
        fid = group_folds(self.groups[tr], k, self.seed)
        oof = np.zeros(len(tr))
        for f in range(k):
            a, b = tr[fid != f], tr[fid == f]
            oof[fid == f], _ = self._fit_pred(a, resid_tr[fid != f], b)
        p_ap, (A, B, v, m) = self._fit_pred(tr, resid_tr, ap)
        ctr, cap = pd.DataFrame({"txt_ridge": oof}), pd.DataFrame({"txt_ridge": p_ap})
        if self.n_svd:
            svd = TruncatedSVD(self.n_svd, random_state=self.seed).fit(A)
            S_tr, S_ap = svd.transform(A), svd.transform(B)
            for j in range(self.n_svd):
                ctr[f"txt_svd{j}"], cap[f"txt_svd{j}"] = S_tr[:, j], S_ap[:, j]
        names = np.array(v.get_feature_names_out())
        top = np.argsort(m.coef_)
        info = {"n_vocab": len(names), "top_pos": names[top[-25:]][::-1].tolist(), "top_neg": names[top[:25]].tolist()}
        return ctr, cap, info
