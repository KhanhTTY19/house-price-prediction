#!/usr/bin/env python
"""Sentence embeddings of title + description (prices masked) with pretrained Vietnamese / multilingual encoders.

This is the embedding experiment of round 2 (decision D81): the embeddings were measured against the TF-IDF text
features with `run_round2.py --steps emb` and did not improve the model (see qc/model_round2_results.csv, settings
emb_*). The script is kept so that the experiment can be reproduced; the final model does not use it.

Unsupervised, computed once for all rows (no price is read). The supervised part (ridge on the location residual,
PCA components) is fitted inside each fold by extra.emb_feature. Needs torch + transformers and, in practice, a GPU
(about 2 minutes per model on one RTX 2080 Ti; much longer on CPU).

Output: data/processed/text_emb_<name>.npy (rows in the order of data.load()) and text_emb_uids.csv.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from src.model.data import PROC, load  # noqa: E402
from src.model.text_model import mask_prices  # noqa: E402

MODELS = {"phobert": "vinai/phobert-base-v2", "e5": "intfloat/multilingual-e5-base"}


def texts_of(df):
    t = (df.title.fillna("").astype(str) + " . " + df.description.fillna("").astype(str)).str.replace(r"\s+", " ", regex=True)
    return t.map(mask_prices).tolist()


@torch.no_grad()
def embed(name, texts, device, batch=64, max_len=256):
    tok = AutoTokenizer.from_pretrained(MODELS[name])
    mdl = AutoModel.from_pretrained(MODELS[name]).to(device).eval()
    if device.startswith("cuda"):
        mdl = mdl.half()
    if name == "e5":
        texts = ["query: " + t for t in texts]
    out = np.zeros((len(texts), mdl.config.hidden_size), dtype=np.float32)
    order = np.argsort([len(t) for t in texts])  # length-sorted batches
    t0 = time.time()
    for i in range(0, len(texts), batch):
        idx = order[i:i + batch]
        enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        h = mdl(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        v = (h * m).sum(1) / m.sum(1).clamp(min=1)           # mean pooling over tokens
        out[idx] = torch.nn.functional.normalize(v.float(), dim=1).cpu().numpy()
        if (i // batch) % 50 == 0:
            print(f"{name}: {i}/{len(texts)} {time.time()-t0:.0f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    df = load()
    texts = texts_of(df)
    pd.DataFrame({"listing_uid": df.listing_uid}).to_csv(os.path.join(PROC, "text_emb_uids.csv"), index=False)
    for name in a.models:
        E = embed(name, texts, a.device)
        np.save(os.path.join(PROC, f"text_emb_{name}.npy"), E)
        print(name, E.shape, "saved", flush=True)


if __name__ == "__main__":
    main()
