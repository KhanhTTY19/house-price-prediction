#!/usr/bin/env python
"""Figures and markdown tables from the model_*.csv results. Writes docs/figures/model_*.png and
docs/model_results.md. Colors: 3-slot categorical palette (blue, orange, aqua) + neutral gray; one hue per job."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.model.data import FIG, QC, ROOT  # noqa: E402
from src.model.evaluate import metrics, price_deciles  # noqa: E402

BLUE, ORANGE, AQUA, GRAY, INK, MUTED = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRAY, "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "figure.dpi": 160})
NAMES = {"base": "Baseline: district median price/m² × area", "ridge": "Ridge + location TE", "ols": "Linear regression (OLS)", "lasso": "LASSO",
         "dtree": "Decision tree", "rf": "Random forest", "hgb": "HistGradientBoosting", "lgbm": "LightGBM",
         "xgb": "XGBoost", "cat": "CatBoost (native categoricals)", "cat_te": "CatBoost + TE"}
# group names written by run_post.py before the code base was switched to English
GROUP_EN = {"Vị trí chi tiết (TE quận/phường | district_old, ward)": "Detailed location (TE district / ward)", "Tỉnh + loại đơn vị": "Province + ward type",
            "Diện tích & kích thước": "Area & dimensions", "Loại nhà": "Property type", "Số tầng/phòng/WC": "Floors / bedrooms / toilets",
            "Đường trước nhà": "Road width", "Pháp lý": "Legal status", "Hướng & nội thất": "Orientation & furnishing", "Nguồn (source)": "Source",
            "Thu nhập cho thuê": "Rental income", "Cờ từ mô tả (txt_*)": "Flags from the text (txt_*)", "Ô cấu trúc (has_*, hẻm xe hơi…)": "Tick-boxes (has_*, alley access…)"}


def rd(name):
    p = os.path.join(QC, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def md(df, floatfmt=".4f"):
    try:
        return df.to_markdown(index=False, floatfmt=floatfmt)
    except ImportError:
        return "```\n" + df.to_string(index=False) + "\n```"


def hbar(ax, labels, vals, errs=None, color=BLUE, fmt="{:.1f}%", xlabel=""):
    yy = np.arange(len(labels))[::-1]
    ax.barh(yy, vals, xerr=errs, color=color, height=0.55, error_kw=dict(ecolor=INK, lw=0.8, capsize=2))
    for y_, v, e in zip(yy, vals, errs if errs is not None else [0] * len(vals)):
        ax.text(v + (e or 0) + max(vals) * 0.01, y_, fmt.format(v), va="center", fontsize=8.5, color=INK)
    ax.set_yticks(yy)
    ax.set_yticklabels(labels)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x")
    ax.set_axisbelow(True)


def fig_compare(res, out):
    s = res[res.variant.isin(["gbest", "fixed"])].groupby("model").agg(m=("medAPE", "mean"), sd=("medAPE", "std"), w=("within20", "mean"))
    dflt = res[res.variant == "default"].groupby("model").medAPE.mean()
    s = s.sort_values("m", ascending=False)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    labels = [NAMES.get(m, m) for m in s.index]
    cols = [GRAY if m == "base" else (AQUA if m == "ridge" else BLUE) for m in s.index]
    yy = np.arange(len(s))[::-1]
    ax[0].barh(yy, s.m * 100, xerr=s.sd.fillna(0) * 100, color=cols, height=0.55, error_kw=dict(ecolor=INK, lw=0.8, capsize=2))
    for y_, m, v in zip(yy, s.index, s.m * 100):
        ax[0].text(v + 0.5, y_, f"{v:.2f}%", va="center", fontsize=8.5, color=INK)
        if m in dflt.index:
            ax[0].plot([dflt[m] * 100], [y_], marker="|", color=ORANGE, ms=12, mew=1.6)
    ax[0].set_yticks(yy)
    ax[0].set_yticklabels(labels)
    ax[0].set_xlabel("median APE on the dev set, GroupKFold(5), 3 seeds (lower is better)")
    ax[0].set_xlim(0, max(s.m * 100) * 1.25)
    ax[0].grid(axis="x")
    ax[0].set_axisbelow(True)
    ax[0].set_title("Median absolute percentage error", loc="left")
    ax[1].barh(yy, s.w * 100, color=cols, height=0.55)
    for y_, v in zip(yy, s.w * 100):
        ax[1].text(v + 0.5, y_, f"{v:.1f}%", va="center", fontsize=8.5, color=INK)
    ax[1].set_yticks(yy)
    ax[1].set_yticklabels([])
    ax[1].set_xlim(0, 100)
    ax[1].set_xlabel("share of listings predicted within ±20%")
    ax[1].grid(axis="x")
    ax[1].set_axisbelow(True)
    ax[1].set_title("Within ±20%", loc="left")
    fig.text(0.01, 0.005, "Bars: best configuration of the nested random search; whiskers: sd over 3 seeds; orange ticks: hand-set parameters of the pilot.",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def fig_decile(oof, y, cols, labels, out):
    dec = price_deciles(y)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    palette = [BLUE, ORANGE, AQUA]
    x = np.arange(10)
    w = 0.8 / len(cols)
    for k, (c, lab) in enumerate(zip(cols, labels)):
        p = oof[c].values
        df = pd.DataFrame({"d": dec, "y": y, "p": p})
        g = df.groupby("d", observed=True).apply(lambda s: pd.Series(metrics(s.y.values, s.p.values)))
        ax[0].bar(x + (k - (len(cols) - 1) / 2) * w, g.medAPE * 100, w * 0.92, color=palette[k], label=lab)
        ax[1].bar(x + (k - (len(cols) - 1) / 2) * w, g.bias_med_pct, w * 0.92, color=palette[k], label=lab)
    for a_ in ax:
        a_.set_xticks(x)
        a_.set_xticklabels([f"D{i}" for i in range(1, 11)])
        a_.grid(axis="y")
        a_.set_axisbelow(True)
    ax[0].set_ylabel("median APE (%)")
    ax[0].set_title("Error by price decile (D1 cheapest, D10 most expensive)", loc="left")
    ax[1].axhline(0, color=INK, lw=0.6)
    ax[1].set_ylabel("median bias (%), positive = over-predicted")
    ax[1].set_title("Bias by price decile", loc="left")
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_coverage(cov, out):
    d = cov[cov.dimension == "decile"]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(10)
    for name, col, lab in [("raw", GRAY, "raw q10/q90"), ("cqr", BLUE, "after CQR calibration")]:
        s = d[d.interval == name].set_index("group").reindex([f"D{i}" for i in range(1, 11)])
        ax.plot(x, s.coverage * 100, marker="o", ms=4, lw=2, color=col, label=lab)
    ax.axhline(80, color=ORANGE, lw=1, ls="--")
    ax.text(9.5, 80.8, "nominal 80%", color=ORANGE, fontsize=8, ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels([f"D{i}" for i in range(1, 11)])
    ax.set_ylabel("coverage of the 80% interval (%)")
    ax.set_title("Interval coverage by price decile", loc="left")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_importance(imp, out):
    g = imp.groupby("group").rmse_increase.agg(["mean", "std"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    hbar(ax, [GROUP_EN.get(k, k) for k in g.index], g["mean"].values, g["std"].values, fmt="{:.3f}", xlabel="increase of RMSE(log) when the whole group is permuted (mean of 5 folds)")
    ax.set_title("Which feature groups matter", loc="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_improve(imp, out):
    s = imp.groupby("setting").agg(m=("medAPE", "mean"), sd=("medAPE", "std"), step=("step", "first")).sort_values("m", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(s) + 1.5))
    hbar(ax, list(s.index), s.m.values * 100, s.sd.fillna(0).values * 100, fmt="{:.2f}%", xlabel="median APE on the dev set (%)")
    ax.set_xlim(min(s.m * 100) * 0.9, max(s.m * 100) * 1.05)
    ax.set_title("Improvement steps (stage 4)", loc="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


R2_NAMES = {"ref_stage4": "reference: stage-4 features (TF-IDF)", "w_inv_group": "re-post weights 1/n", "w_sqrt_inv_group": "re-post weights 1/√n",
            "ext_small": "external street prices (5 columns)", "ext_all": "external street prices (all columns)", "ext_all_model": "external prices + transfer model",
            "geo_coords": "coordinates + distance to centre", "geo_knn": "coordinates + k-NN price", "geo_knn_extknn": "coordinates + k-NN + external k-NN",
            "emb_phobert": "PhoBERT (ridge + PCA)", "emb_phobert_nopca": "PhoBERT (ridge)", "emb_e5": "multilingual-e5 (ridge + PCA)",
            "combo": "external prices + coordinates", "combo_minus_ext": "combination without external prices", "combo_minus_geo": "combination without coordinates",
            "tuned_combo": "combination, re-tuned", "stage4params_combo": "combination, stage-4 parameters"}


R2_NAMES.update({
    "geo_old": "built coordinates (from the address)", "geo_old_knn": "built coordinates + k-NN price",
    "geo_new": "source's coordinates", "geo_new_knn": "source's coordinates + k-NN price",
    "geo_new_strict": "source's coordinates, weak points removed", "geo_new_strict_knn": "source's coordinates, weak points removed + k-NN",
    "geo_new_fb": "source's coordinates, gaps from built ones", "geo_new_fb_knn": "source's coordinates, gaps from built ones + k-NN",
    "geo_both": "both coordinate sets", "geo_both_knn": "both coordinate sets + k-NN", "poster_flags": "poster type",
    "emb_e5_nopca": "multilingual-e5 (ridge)", "combo_geo_none": "external prices, no coordinates",
    "combo_geo_old": "external prices + built coordinates", "combo_geo_new": "external prices + source's coordinates",
    "combo_geo_new_strict": "external prices + source's coordinates, weak removed", "combo_geo_new_fb": "external prices + source's coordinates, gaps filled",
    "combo_geo_both": "external prices + both coordinate sets",
    "tuned_combo": "both coordinate sets, re-tuned (run r3a)", "stage4params_combo": "both coordinate sets, stage-4 parameters (run r3a)"})


def latest(r2):
    """model_round2_results.csv keeps every run; when a later run repeats a setting, keep the last run's rows."""
    if "run" not in r2:
        return r2
    last = r2.groupby("setting").run.transform("last")
    return r2[r2.run == last]


def fig_round2(r2, out):
    s = r2[~r2.setting.str.startswith(("final_", "ens_"))].groupby("setting").agg(m=("medAPE", "mean"), sd=("medAPE", "std")).sort_values("m", ascending=False)
    labels = [R2_NAMES.get(k, k) for k in s.index]
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(s) + 1.5))
    hbar(ax, labels, s.m.values * 100, s.sd.fillna(0).values * 100, fmt="{:.2f}%", xlabel="median APE on the dev set (%), CatBoost + TE, 3 seeds")
    ax.set_xlim(min(s.m * 100) * 0.9, max(s.m * 100) * 1.05)
    ax.set_title("Round 3 (data version 2): new information sources", loc="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    parts = ["# Modelling results\n", "Generated by `src/model/report.py` from `data/processed/qc/model_*.csv`. Every number is on "
             "**data version 2** (26282 listings; dev 22327 / test 3955, grouped by `split_group`), round 3 of the modelling "
             "(decision log D95-D108). Version-1 results: `data/processed/qc/v1/` and commit `845c8af`.\n"]
    res = rd("model_compare_results.csv")
    if res is not None:
        fig_compare(res, os.path.join(FIG, "model_compare.png"))
        s = res[res.variant.isin(["gbest", "fixed", "default", "nested"])].groupby(["model", "variant"]).agg(
            medAPE=("medAPE", "mean"), sd=("medAPE", "std"), within20=("within20", "mean"), R2=("R2", "mean"), bias=("bias_med_pct", "mean")).reset_index().sort_values("medAPE")
        s["model"] = s.model.map(lambda m: NAMES.get(m, m))
        parts += ["\n## Stage 1: model comparison (dev set, GroupKFold(5), 3 seeds)\n", "![](figures/model_compare.png)\n", md(s)]
        v = res[res.variant.str.startswith(("A3", "C1"))].groupby(["model", "variant"]).agg(medAPE=("medAPE", "mean"), sd=("medAPE", "std"), note=("note", "first")).reset_index()
        if not v.empty:
            parts += ["\n### Feature variants (A3 flag selection on train, C1 location encoding levels)\n", md(v)]
        sn = res[res.variant.str.startswith("sanity")][["model", "variant", "medAPE", "R2", "note"]]
        if not sn.empty:
            parts += ["\n### Sanity checks\n", md(sn)]
    try:
        oof = pd.read_parquet(os.path.join(QC, "model_oof_predictions.parquet"))
    except Exception:
        oof = None
    sw = rd("model_weights_sweep.csv")
    if sw is not None:
        a = sw.groupby("alpha")[["medAPE", "within20", "bias_D1", "bias_D10", "medAPE_D1", "medAPE_D10"]].mean().reset_index()
        parts += ["\n## Stage 2: sample weights on the price tails (B1)\n", md(a)]
        post = os.path.join(QC, "model_oof_post.parquet")
        if oof is not None and os.path.exists(post):
            oof = oof.merge(pd.read_parquet(post).drop(columns=["y_log"]), on="listing_uid")
            w1 = [c for c in oof.columns if "__w1.0_s0" in c]
            base = [c for c in oof.columns if w1 and c == w1[0].split("__")[0] + "__gbest_s0"]
            if base and w1:
                fig_decile(oof, oof.y_log.values, [base[0], w1[0]], ["no weights", "weights α=1"], os.path.join(FIG, "model_bias_by_decile.png"))
                parts += ["![](figures/model_bias_by_decile.png)\n"]
    iv = rd("model_intervals.csv")
    if iv is not None:
        parts += ["\n## Stage 2: quantile loss and 80% prediction intervals (B2)\n", md(iv)]
        cov = rd("model_intervals_coverage.csv")
        if cov is not None:
            fig_coverage(cov, os.path.join(FIG, "model_interval_coverage.png"))
            parts += ["![](figures/model_interval_coverage.png)\n"]
    sg = rd("model_segments.csv")
    if sg is not None:
        parts += ["\n## Stage 3: price segments (A2)\n", md(sg[["method", "cuts", "seed", "accuracy", "macro_f1", "f1_low", "f1_mid", "f1_high", "adjacent_acc"]])]
        cm = rd("model_segments_confusion.csv")
        if cm is not None:
            parts += ["\nConfusion matrix (rows = true, columns = predicted):\n", md(cm, floatfmt=".0f")]
    rg = rd("model_regions.csv")
    if rg is not None:
        parts += ["\n## Stage 3: Hà Nội, small provinces, a separate Hồ Chí Minh City model (B3)\n", md(rg.groupby(["setting", "group"]).agg(n=("n", "first"), medAPE=("medAPE", "mean"), within20=("within20", "mean")).reset_index())]
    im = rd("model_group_importance.csv")
    if im is not None:
        fig_importance(im, os.path.join(FIG, "model_group_importance.png"))
        parts += ["\n## Stage 3: importance by feature group (C3)\n", "![](figures/model_group_importance.png)\n",
                  md(im.groupby("group").rmse_increase.agg(["mean", "std"]).sort_values("mean", ascending=False).reset_index())]
    dr = rd("model_drift_example.csv")
    if dr is not None:
        parts += ["\n## Stage 3: drift adjustment (D1), example of a median 5.85 billion VND house (not offered in the demo, D108)\n", md(dr, floatfmt=".3f")]
    ip = rd("model_improve_results.csv")
    if ip is not None:
        fig_improve(ip, os.path.join(FIG, "model_improve.png"))
        s = ip.groupby(["step", "setting"]).agg(medAPE=("medAPE", "mean"), sd=("medAPE", "std"), within20=("within20", "mean"), R2=("R2", "mean"), note=("note", "first")).reset_index().sort_values("medAPE")
        parts += ["\n## Stage 4: lowering medAPE (ensemble, street encoding, text, target, re-tuning)\n", "![](figures/model_improve.png)\n", md(s)]
        fj = os.path.join(QC, "model_improve_final.json")
        if os.path.exists(fj):
            parts += ["\nFinal configuration:\n```json\n" + open(fj).read() + "\n```\n"]
    ho = rd("model_holdout_results.csv")
    if ho is not None:
        parts += ["\n## Stage 5: held-out test set (15% of house groups, first scoring)\n", md(ho)]
        hb = rd("model_holdout_breakdown.csv")
        if hb is not None:
            parts += ["\nError breakdown on the test set:\n", md(hb)]
        hs = rd("model_holdout_segments.csv")
        if hs is not None:
            parts += ["\nSegments on the test set:\n", md(hs)]
    r2 = rd("model_round2_results.csv")
    if r2 is not None:
        r2 = latest(r2)
        fig_round2(r2, os.path.join(FIG, "model_round2.png"))
        s = r2.groupby(["step", "setting"]).agg(medAPE=("medAPE", "mean"), sd=("medAPE", "std"), within20=("within20", "mean"), R2=("R2", "mean"), note=("note", "first")).reset_index().sort_values("medAPE")
        s["setting"] = s.setting.map(lambda k: R2_NAMES.get(k, k))
        parts += ["\n## New information sources, combination, tuning and final models (round 3)\n",
                  "Reference = the stage-4 features (TF-IDF) with CatBoost + TE, same GroupKFold(5) × 3 seeds on the dev set; no setting is tuned on its own. "
                  "External prices: tinixai, 1.22 M house listings 06/2025-03/2026 (look-up by province|district|street, never our own prices). "
                  "Built coordinates: street centroids from Nominatim + the OSM Vietnam extract, ward centroid as fallback; source's coordinates: "
                  "Nhà Tốt API and verified Alonhadat geocodes (D86, D90); external k-NN: 12.7 k Hồ Chí Minh City listings with lat/lng. "
                  "When a setting was run twice, the last run is shown (column `run` of the csv).\n",
                  "![](figures/model_round2.png)\n", md(s)]
        gp = rd("model_diag_geo_paired.csv")
        if gp is not None:
            parts += ["\nCoordinate options against no coordinates, paired over the 15 folds (first round-3 run):\n", md(gp)]
        dp = rd("model_diag_paired.csv")
        if dp is not None:
            parts += ["\nFinal models against CatBoost + TE, paired over the 15 folds:\n", md(dp[dp.reference == "cat_te"])]
        fj = os.path.join(QC, "model_round2_final.json")
        if os.path.exists(fj):
            parts += ["\nFinal configuration:\n```json\n" + open(fj).read() + "\n```\n"]
    for name, title in [("model_recheck_weights.csv", "Re-check on the final features: tail weights"),
                        ("model_recheck_regions.csv", "Re-check on the final features: Hồ Chí Minh City-only model"),
                        ("model_recheck_importance.csv", "Re-check on the final features: permutation importance by feature group")]:
        t = rd(name)
        if t is not None:
            parts += [f"\n### {title}\n", md(t)]
    ho3 = rd("model_holdout_results_r3.csv")
    if ho3 is not None:
        parts += ["\n## Held-out test set, data version 2 (3955 listings, scored once, 5 seeds)\n", md(ho3)]
        for name, title, fmt in [("model_holdout_subgroups_r3.csv", "Test subgroups: external overlap and near-copies in dev (`src/model_check/ext_overlap.py`)", ".4f"),
                                 ("leak_twins.csv", "Near-copies (same street, floors, bedrooms, area within 5%; price not used)", ".4f"),
                                 ("model_demo_eval.csv", "Demo conditions (scored through `predictor.py`)", ".4f"),
                                 ("model_holdout_breakdown_r3.csv", "Error breakdown on the test set", ".4f"),
                                 ("model_holdout_segments_r3.csv", "Segments on the test set", ".4f"),
                                 ("model_holdout_interval_by_decile_r3.csv", "Coverage of the 80% interval by price decile", ".3f"),
                                 ("ext_overlap_summary.csv", "Overlap with the external listings (match rate and placebo)", ".2f"),
                                 ("noise_floor.csv", "Reference point: spread of the asking prices of one house (not a lower bound)", ".4f")]:
            t = rd(name)
            if t is not None:
                parts += [f"\n{title}:\n", md(t, floatfmt=fmt)]
    with open(os.path.join(ROOT, "docs", "model_results.md"), "w") as fh:
        fh.write("\n".join(parts))
    print("wrote docs/model_results.md and figures")


if __name__ == "__main__":
    main()
