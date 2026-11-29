"""Figures for the time analysis (docs/figures/time_index.png, time_raw_vs_adjusted.png)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
QC = os.path.join(ROOT, "data", "processed", "qc"); FIG = os.path.join(ROOT, "docs", "figures")
os.makedirs(FIG, exist_ok=True)
COL = {"s1_2023_24": "#2B6CB0", "tinixai_2025_26": "#DD6B20", "ours_2026_11": "#2F855A",
       "hcm_crawl_2022_23": "#805AD5", "kaggle_2024_undated": "#718096"}
LAB = {"s1_2023_24": "s1 (2023–04/2024)", "tinixai_2025_26": "tinixai (06/2025–03/2026)", "ours_2026_11": "Our own crawl (10–11/2026)",
       "hcm_crawl_2022_23": "crawl_data (HCM 2022–23)", "kaggle_2024_undated": "Kaggle 2024 (month unknown)"}
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=False)
for ax, (slug, title) in zip(axes, [("hanoi", "Hà Nội"), ("hcm", "TP. Hồ Chí Minh")]):
    d = pd.read_csv(os.path.join(QC, f"time_index_{slug}.csv"))
    for w, g in d.groupby("window"):
        if w == "kaggle_2024_undated":
            ax.scatter([pd.Timestamp("2024-07-01")], g.index_pct_vs_ref, s=60, facecolors="none", edgecolors=COL[w], linewidths=1.8, label=LAB[w], zorder=3)
            ax.errorbar([pd.Timestamp("2024-07-01")], g.index_pct_vs_ref, xerr=pd.Timedelta(days=150), color=COL[w], lw=1, alpha=.6)
            continue
        x = pd.to_datetime(g.period + "-01")
        ax.fill_between(x, g.lo95, g.hi95, color=COL[w], alpha=.18, lw=0)
        ax.plot(x, g.index_pct_vs_ref, "-o", color=COL[w], ms=3.5, lw=1.8, label=LAB[w])
    ax.axhline(0, color="#999", lw=.8, ls=":")
    ax.set_title(f"{title}", loc="left", fontweight="bold")
    ax.set_ylabel("Price/m² vs 06/2025 (%), same district – area – position")
    ax.grid(axis="y", alpha=.25)
    ax.axvspan(pd.Timestamp("2024-05-01"), pd.Timestamp("2025-05-31"), color="#EEE", alpha=.8, lw=0)
    ax.axvspan(pd.Timestamp("2026-04-01"), pd.Timestamp("2026-09-30"), color="#EEE", alpha=.8, lw=0)
    ax.text(pd.Timestamp("2024-11-15"), ax.get_ylim()[0] * .92 if ax.get_ylim()[0] < 0 else 0, "no data\nyet", ha="center", fontsize=8, color="#777")
    ax.text(pd.Timestamp("2026-07-01"), ax.get_ylim()[0] * .92 if ax.get_ylim()[0] < 0 else 0, "no data\nyet", ha="center", fontsize=8, color="#777")
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
axes[1].legend(*[[h for h, l in zip(*axes[1].get_legend_handles_labels()) if "crawl_data" in l],
                 [l for l in axes[1].get_legend_handles_labels()[1] if "crawl_data" in l]], frameon=False, fontsize=8, loc="lower right")
fig.suptitle("Monthly price index after controlling for district, area and position (shaded band = approx. 95% confidence interval).\n"
             "Only comparisons within the SAME colour (same source) are reliable; jumps between colours mix in source differences.", fontsize=9.5, y=1.02)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "time_index.png"), dpi=170, bbox_inches="tight"); plt.close(fig)

# raw median vs adjusted within tinixai
raw = pd.read_csv(os.path.join(QC, "time_raw_vs_adjusted.csv"))
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, (slug, city) in zip(axes, [("hanoi", "Hà Nội"), ("hcm", "Hồ Chí Minh")]):
    d = pd.read_csv(os.path.join(QC, f"time_index_{slug}.csv")); d = d[d.window == "tinixai_2025_26"]
    r = raw[(raw.city == city) & raw.period.isin(d.period)].set_index("period").loc[d.period]
    x = pd.to_datetime(d.period + "-01")
    ax.plot(x, (r.raw_median_mil.values / r.raw_median_mil.values[0] - 1) * 100, "-s", color="#718096", lw=1.6, ms=4, label="Raw median (uncontrolled)")
    ax.plot(x, d.index_pct_vs_ref.values, "-o", color="#DD6B20", lw=2, ms=4, label="Index controlled for district/area/position")
    ax.axhline(0, color="#999", lw=.8, ls=":"); ax.set_title(city, loc="left", fontweight="bold"); ax.grid(axis="y", alpha=.25)
    ax.set_ylabel("% vs 06/2025")
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle("tinixai: the raw median is distorted by listing composition; only the controlled index reflects prices", fontsize=10, y=1.03)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "time_raw_vs_adjusted.png"), dpi=170, bbox_inches="tight"); plt.close(fig)
print(raw[raw.period.str.startswith("202")].assign(p=lambda x: x.period).query("p>='2025-06' and p<='2026-03'").pivot(index="period", columns="city", values="raw_median_mil").round(1).to_string())
