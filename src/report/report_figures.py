"""Figures of the written report drawn from stored results (no model is fitted, nothing is recomputed).

    python src/report/report_figures.py        -> docs/figures/report/*.png

- pipeline.png        diagram of the final pipeline (no data)
- model_compare.png   data/processed/qc/s2/steps_compare/results.csv (seven methods and step A)
- feature_steps.png   steps_compare (A, B), coords3 (B_own), ablation_decision (S4 = step C, S2 = step D)
- dev_decile.png      data/processed/qc/s2/diag_analysis/error_breakdown.csv (as notebook 06, section 8)
- test_scatter.png    data/processed/qc/s2/final_test/test_predictions.csv (as notebook 07)
- test_decile.png     data/processed/qc/s2/final_test/test_breakdown.csv (as notebook 07)
The plotted numbers are those of the stored tables; the figures are redrawn with larger text for print.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S2 = os.path.join(ROOT, "data", "processed", "qc", "s2")
OUT = os.path.join(ROOT, "docs", "figures", "report")
BLUE, ORANGE, GRAY, DARK = "#2a6fdb", "#e8743b", "#9aa0a6", "#1f2937"
plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name), dpi=220, bbox_inches="tight")
    plt.close(fig)


def pipeline():
    fig, ax = plt.subplots(figsize=(11.5, 7.4))
    ax.set_xlim(0, 100); ax.set_ylim(0, 74); ax.axis("off")

    def box(x, y, w, h, text, fc="#eef3fb", ec=BLUE, bold=False, size=11):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", fc=fc, ec=ec, lw=1.3))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=DARK, weight="bold" if bold else "normal", linespacing=1.3)

    def arrow(x1, y1, x2, y2, text=None, dx=1.0, dy=0.0, ha="left"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.3, shrinkA=1, shrinkB=1))
        if text:
            ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, text, fontsize=10, color=DARK, ha=ha, va="center")

    box(8, 62, 20, 10, "Raw listings\nAlonhadat 2,211\nNhà Tốt 24,705", fc="#f4f4f5", ec=GRAY)
    box(35, 62, 27, 10, "Cleaning and integration\n26,282 listings", bold=True)
    arrow(28, 67, 35, 67)
    box(1, 52.5, 36, 6, "Development set, 22,327 listings", fc="#e9f7ef", ec="#2e9e5b")
    box(52, 52.5, 36, 6, "Test set, 3,955 listings", fc="#fdeee6", ec=ORANGE)
    arrow(42, 62, 25, 58.8); arrow(56, 62, 68, 58.8)
    ax.text(49, 60.0, "split by split group", fontsize=10, color=DARK, ha="center", va="center")
    arrow(19, 52.5, 19, 47.8, "fit", dx=1.0)
    box(1, 31, 36, 16.5, "Fit on development rows\n\nfeature transformations\n(target encoding, TF-IDF + SVD)\nand five CatBoost-TE models", fc="#e9f7ef", ec="#2e9e5b")
    box(52, 31, 36, 16.5, "Apply the frozen transformations\nand models\n\n111 feature columns per listing,\nfive predictions averaged on the log scale", fc="#fdeee6", ec=ORANGE)
    arrow(70, 52.5, 70, 47.8, "apply", dx=1.0)
    arrow(37, 39.5, 52, 39.5, "frozen state", dx=0, dy=1.8, ha="center")
    box(90.5, 33, 9, 13, "Demo\nform\n(new\nlisting)", fc="#f4f4f5", ec=GRAY, size=10)
    arrow(90.5, 39.5, 88.3, 39.5)
    box(1, 9, 36, 14, "External sources, used as fixed lookup tables\nand a fixed transfer model:\n1.2 M external listings, OpenStreetMap,\nexternal street centres", fc="#fff7e0", ec="#c99a06", size=10)
    arrow(19, 23, 19, 30.7)
    arrow(37, 18, 58, 30.7)
    box(56, 5, 28, 12, "Predicted asking price\nand price segment", fc="#e9f7ef", ec="#2e9e5b", bold=True)
    arrow(70, 31, 70, 17.3)
    save(fig, "pipeline.png")

def model_compare():
    r = pd.read_csv(os.path.join(S2, "steps_compare", "results.csv"))
    names = {"M_base": "District baseline", "M_ols": "OLS", "M_ridge": "Ridge", "M_dtree": "Decision tree", "M_rf": "Random forest",
             "M_xgb": "XGBoost", "M_cat_te": "CatBoost-TE (baseline parameters)", "A": "CatBoost-TE (comparison configuration)"}
    g = r[r.setting.isin(names)].groupby("setting").medAPE.agg(["mean", "std"]) * 100
    g = g.loc[list(names)].sort_values("mean", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    cols = [GRAY if s == "A" else BLUE for s in g.index]
    ax.barh([names[s] for s in g.index], g["mean"], xerr=g["std"], color=cols, height=0.62)
    for i, v in enumerate(g["mean"]):
        ax.text(v + 0.35, i, f"{v:.2f}%", va="center", fontsize=10)
    ax.set_xlabel("medAPE on the development set (%), mean of three seeds"); ax.set_xlim(0, 30)
    ax.text(29.5, 0, "grey bar: step A reference", ha="right", va="center", fontsize=10, color=DARK)
    save(fig, "model_compare.png")
    return g


def feature_steps():
    sc = pd.read_csv(os.path.join(S2, "steps_compare", "results.csv"))
    ab = pd.read_csv(os.path.join(S2, "ablation_decision", "results.csv"))
    c3 = pd.read_csv(os.path.join(S2, "coords3", "results.csv"))
    m = lambda d, s: d[d.setting == s].medAPE.mean() * 100
    steps = [("A\nlisting\nfeatures", m(sc, "A")), ("B\n+ coordinates", m(sc, "B")), ("C\n+ external\nprior", m(ab, "S4")),
             ("D\n+ transfer\nmodel", m(ab, "S2"))]
    opts = [("No\ncoordinates", m(sc, "A")), ("Listing-provided\ncoordinates", m(c3, "B_own")), ("Built from\nthe address", m(sc, "B"))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw=dict(width_ratios=[1.25, 1]))
    for ax, data, cols, title in [(axes[0], steps, [GRAY, BLUE, BLUE, BLUE], "Feature steps A to D"),
                                  (axes[1], opts, [GRAY, ORANGE, BLUE], "Coordinate options on top of step A")]:
        ax.bar(range(len(data)), [v for _, v in data], color=cols, width=0.62)
        for i, (_, v) in enumerate(data):
            ax.text(i, v + 0.3, f"{v:.2f}%", ha="center", fontsize=11)
        ax.set_xticks(range(len(data))); ax.set_xticklabels([s for s, _ in data]); ax.set_ylim(0, 17.5)
        ax.set_ylabel("medAPE (%)"); ax.set_title(title, loc="left")
    plt.tight_layout()
    save(fig, "feature_steps.png")
    return steps, opts

def decile(csv, name, title):
    b = pd.read_csv(csv)
    d = b[b.dimension == "price_decile"].assign(k=lambda t: t.group.str[1:].astype(int)).sort_values("k")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3))
    axes[0].plot(d.k, d.medAPE * 100, "o-", color=BLUE, lw=2)
    axes[0].set_xlabel("price decile (1 = cheapest)"); axes[0].set_ylabel("medAPE (%)"); axes[0].set_xticks(range(1, 11))
    axes[0].set_title(f"Error by price decile, {title}", loc="left")
    axes[1].bar(d.k, d.bias_med_pct, 0.62, color=[ORANGE if v > 0 else BLUE for v in d.bias_med_pct])
    axes[1].axhline(0, color=GRAY, lw=1); axes[1].set_xlabel("price decile (1 = cheapest)"); axes[1].set_ylabel("median bias (%)")
    axes[1].set_xticks(range(1, 11)); axes[1].set_title("Over-prediction (+) and under-prediction (−)", loc="left")
    plt.tight_layout()
    save(fig, name)
    return d


def test_scatter():
    p = pd.read_csv(os.path.join(S2, "final_test", "test_predictions.csv"))
    price, pred = np.exp(p.y_log) / 1e9, np.exp(p.pred_log) / 1e9
    lo, hi = 0.15, 700.0
    assert price.min() > lo and price.max() < hi and pred.min() > lo and pred.max() < hi  # every listing is drawn
    e = np.abs(pred / price - 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ax = axes[0]
    ax.scatter(price, pred, s=5, alpha=0.3, color=BLUE)
    lim = np.array([lo, hi])
    ax.plot(lim, lim, color=DARK, lw=1)
    ax.plot(lim, 1.2 * lim, color=ORANGE, lw=1.1, ls="--"); ax.plot(lim, 0.8 * lim, color=ORANGE, lw=1.1, ls="--")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("asking price P (billion VND)"); ax.set_ylabel("predicted price (billion VND)")
    ax.set_title(f"All {len(p):,} test listings, dashed lines 0.8P and 1.2P", loc="left", fontsize=11)
    ax = axes[1]
    ax.hist(p.pred_log - p.y_log, bins=60, color=BLUE, alpha=0.85); ax.axvline(0, color=ORANGE, lw=1.2)
    ax.set_xlabel("log(predicted) − log(actual)"); ax.set_ylabel("listings"); ax.set_title("Residuals on the log scale", loc="left")
    plt.tight_layout()
    save(fig, "test_scatter.png")
    return float(np.median(e)), float((e <= 0.2).mean())

if __name__ == "__main__":
    pipeline()
    print(model_compare().round(2))
    print(feature_steps())
    d = decile(os.path.join(S2, "diag_analysis", "error_breakdown.csv"), "dev_decile.png", "development set")
    print(d[["group", "medAPE", "bias_med_pct"]].round(3).to_string())
    d = decile(os.path.join(S2, "final_test", "test_breakdown.csv"), "test_decile.png", "test set")
    print(d[["group", "medAPE", "bias_med_pct"]].round(3).to_string())
    med, w20 = test_scatter()
    print("test medAPE", round(med * 100, 2), "within 20%", round(w20 * 100, 1))
