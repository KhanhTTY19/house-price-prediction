"""Plain price histograms for the progress report: data and axis labels only.
Usage: python make_figures.py   -> figures/price_hist.png, figures/price_hist_log.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, MUTED, GRID, BAR, MEAN = "#12343B", "#5A6B6E", "#DCE3E2", "#1F6F8B", "#C8553D"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})

price = pd.read_csv("data/chotot_alonhadat_clean.csv", usecols=["price_vnd"])["price_vnd"].to_numpy() / 1e9
mean, median = price.mean(), np.median(price)
log_mean = 10 ** np.log10(price).mean()  # mean of log price, shown back in billion VND


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.set_ylabel("Number of ads")


fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
ax.hist(price, bins=np.arange(0, 52.5, 2.5), range=(0, 50), color=BAR, edgecolor="white", linewidth=0.8)
ax.set_xlim(-4, 50)
ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
top = ax.get_ylim()[1]
ax.axvline(median, color=INK, linewidth=2)
ax.axvline(mean, color=MEAN, linewidth=2, linestyle="--")
ax.text(median - 0.5, top * 0.94, f"median {median:.1f}", ha="right", color=INK, fontsize=12)
ax.text(mean + 0.5, top * 0.80, f"mean {mean:.1f}", ha="left", color=MEAN, fontsize=12)
ax.set_xlabel("Asking price (billion VND)")
style(ax)
fig.tight_layout()
fig.savefig("figures/price_hist.png")

fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
ax.hist(price, bins=np.logspace(np.log10(price.min()), np.log10(price.max()), 35), color=BAR, edgecolor="white", linewidth=0.8)
ax.set_xscale("log")
ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
top = ax.get_ylim()[1]
ax.axvline(median, color=INK, linewidth=2)
ax.axvline(log_mean, color=MEAN, linewidth=2, linestyle="--")
ax.text(median / 1.08, top * 0.95, f"median {median:.1f}", ha="right", color=INK, fontsize=12)
ax.text(log_mean * 1.08, top * 0.95, f"mean of log {log_mean:.1f}", ha="left", color=MEAN, fontsize=12)
ax.set_xticks([0.2, 1, 5, 10, 50, 200])
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("Asking price (billion VND, log scale)")
style(ax)
fig.tight_layout()
fig.savefig("figures/price_hist_log.png")
# 3) same data with the horizontal axis showing log10 of the price itself
lg = np.log10(price)
fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
ax.hist(lg, bins=35, color=BAR, edgecolor="white", linewidth=0.8)
ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
top = ax.get_ylim()[1]
ax.axvline(np.median(lg), color=INK, linewidth=2)
ax.axvline(lg.mean(), color=MEAN, linewidth=2, linestyle="--")
ax.text(np.median(lg) - 0.03, top * 0.95, f"median {np.median(lg):.2f}", ha="right", color=INK, fontsize=12)
ax.text(lg.mean() + 0.03, top * 0.95, f"mean {lg.mean():.2f}", ha="left", color=MEAN, fontsize=12)
ax.set_xlabel("log10 of asking price (price in billion VND)")
style(ax)
fig.tight_layout()
fig.savefig("figures/price_hist_log10.png")
print("n", len(price), "| above 50 billion:", int((price > 50).sum()), "| min", round(price.min(), 3), "max", round(price.max(), 1))
