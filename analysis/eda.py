"""Exploratory figures: distributions, relationships, correlations, Box-Cox.

Each figure is rendered twice (light/dark) against the site's page colors.
"""

import json

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from spec import load
from style import RESULTS, dollars, each_theme, save, seq_cmap

PLOT_SAMPLE = 40_000  # points are hexbinned; a sample keeps files small


def fig_price_distribution(df):
    for name, t in each_theme():
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
        bins = np.linspace(0, 125_000, 60)
        axes[0].hist(df["price"], bins=bins, color=t["s1"], edgecolor=t["surface"],
                     linewidth=0.4)
        axes[0].set_title("price")
        axes[0].xaxis.set_major_formatter(mtick.FuncFormatter(dollars))
        med = df["price"].median()
        axes[0].axvline(med, color=t["ink"], linewidth=1)
        axes[0].annotate(f"median {dollars(med)}", xy=(med, 1), xycoords=("data", "axes fraction"),
                         xytext=(6, -14), textcoords="offset points",
                         color=t["ink"], fontsize=9.5)
        lbins = np.linspace(np.log(1000), np.log(125_000), 60)
        axes[1].hist(df["log_price"], bins=lbins, color=t["s1"],
                     edgecolor=t["surface"], linewidth=0.4)
        axes[1].set_title("log(price)")
        ticks = [1000, 3000, 10_000, 30_000, 100_000]
        axes[1].set_xticks(np.log(ticks))
        axes[1].set_xticklabels([dollars(v) for v in ticks])
        for ax in axes:
            ax.set_ylabel("listings")
            ax.tick_params(length=0)
        fig.suptitle("")
        save(fig, name, "01-price-distribution")


def _hexbin(df, xcol, xlabel, stem, xline=None):
    s = df.sample(PLOT_SAMPLE, random_state=7)
    for name, t in each_theme():
        fig, ax = plt.subplots(figsize=(8.6, 4.4))
        hb = ax.hexbin(s[xcol], s["price"], gridsize=48, cmap=seq_cmap(t),
                       mincnt=1, linewidths=0.2, edgecolors=t["surface"],
                       yscale="log")
        med = df.groupby(df[xcol].round() if xcol == "age"
                         else (df[xcol] // 10_000 * 10_000 + 5_000))["price"].median()
        med = med[med.index.to_series().between(*ax.get_xlim())]
        ax.plot(med.index, med.values, color=t["s2"], linewidth=2)
        k = int(len(med) * 0.72)
        ax.annotate("median", xy=(med.index[k], med.values[k]),
                    xytext=(0, 10), textcoords="offset points",
                    color=t["ink"], fontsize=9.5, ha="center")
        ax.set_yticks([1000, 3000, 10_000, 30_000, 100_000])
        ax.yaxis.set_major_formatter(mtick.FuncFormatter(dollars))
        ax.set_xlabel(xlabel)
        ax.set_ylabel("price (log scale)")
        ax.tick_params(length=0)
        cb = fig.colorbar(hb, ax=ax, pad=0.02, aspect=28)
        cb.set_label("listings", color=t["ink2"])
        cb.ax.tick_params(color=t["muted"], labelcolor=t["ink2"], length=0)
        cb.outline.set_visible(False)
        save(fig, name, stem)


def fig_brand_medians(df):
    med = df.groupby("manufacturer")["price"].median().sort_values()
    n = df["manufacturer"].value_counts()
    for name, t in each_theme():
        fig, ax = plt.subplots(figsize=(7.4, 8.4))
        y = np.arange(len(med))
        ax.hlines(y, 0, med.values, color=t["grid"], linewidth=1)
        ax.plot(med.values, y, "o", color=t["s1"], markersize=7,
                markeredgecolor=t["surface"], markeredgewidth=1.5)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{m}  ({n[m]:,})" for m in med.index], fontsize=9)
        ax.xaxis.set_major_formatter(mtick.FuncFormatter(dollars))
        ax.set_xlabel("median asking price (listing count in parentheses)")
        ax.grid(axis="y", visible=False)
        ax.tick_params(length=0)
        ax.margins(y=0.015)
        save(fig, name, "04-brand-medians")


def fig_correlations(df):
    cols = ["price", "log_price", "age", "odometer", "cylinders"]
    labels = ["price", "log(price)", "age", "odometer", "cylinders"]
    corr = df[cols].corr(method="pearson")
    for name, t in each_theme():
        fig, ax = plt.subplots(figsize=(6.4, 5.2))
        # diverging: blue positive, red negative, neutral near zero
        from matplotlib.colors import LinearSegmentedColormap
        neutral = "#f0efec" if name == "light" else "#383835"
        cmap = LinearSegmentedColormap.from_list(
            "div", [t["neg"], neutral, t["s1"]])
        im = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1)
        ax.set_xticks(range(len(cols)), labels, rotation=30, ha="right")
        ax.set_yticks(range(len(cols)), labels)
        for i in range(len(cols)):
            for j in range(len(cols)):
                v = corr.iloc[i, j]
                strong = abs(v) > 0.55
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=9.5,
                        color=(t["surface"] if strong else t["ink"]))
        ax.grid(False)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        cb = fig.colorbar(im, ax=ax, pad=0.02, aspect=28)
        cb.set_label("Pearson r", color=t["ink2"])
        cb.ax.tick_params(color=t["muted"], labelcolor=t["ink2"], length=0)
        cb.outline.set_visible(False)
        save(fig, name, "05-correlations")
    return corr


def fig_boxcox():
    with open(RESULTS / "boxcox_profile.json") as f:
        bc = json.load(f)
    lam = np.array(bc["lambdas"])
    ll = np.array(bc["loglik"])
    ll = ll - ll.max()  # plot relative to max
    cut = bc["cut"] - max(bc["loglik"])
    for name, t in each_theme():
        fig, ax = plt.subplots(figsize=(8.2, 3.8))
        ax.plot(lam, ll, color=t["s1"])
        inside = (ll >= cut)
        ax.fill_between(lam[inside], ll[inside], cut, color=t["s1"], alpha=0.10)
        ax.axhline(cut, color=t["baseline"], linewidth=1)
        ax.annotate("95% interval", xy=(lam[inside][-1], cut), xytext=(10, 2),
                    textcoords="offset points", color=t["ink2"], fontsize=9.5)
        for x, lab in [(bc["mle"], f"$\\hat\\lambda$ = {bc['mle']:.2f}"),
                       (0.0, "$\\lambda$ = 0 (log)")]:
            ax.axvline(x, color=t["s2"] if x == 0 else t["ink"],
                       linewidth=1.2)
            ax.annotate(lab, xy=(x, 0.06), xycoords=("data", "axes fraction"),
                        xytext=(6, 0), textcoords="offset points",
                        color=t["ink"], fontsize=9.5)
        ax.set_xlabel("Box-Cox $\\lambda$")
        ax.set_ylabel("profile log-likelihood\n(relative to max)")
        ax.set_ylim(min(ll.min(), cut * 30), ll.max() * 1.1 + 2)
        ax.set_xlim(-0.3, 0.5)
        ax.tick_params(length=0)
        save(fig, name, "06-boxcox")


def summary_stats(df, corr):
    med_by_type = df.groupby("type")["price"].median().sort_values()
    stats = {
        "n": len(df),
        "n_manufacturers": int(df["manufacturer"].nunique()),
        "price_median": float(df["price"].median()),
        "price_mean": float(df["price"].mean()),
        "price_skew": float(df["price"].skew()),
        "log_price_skew": float(df["log_price"].skew()),
        "age_median": float(df["age"].median()),
        "odometer_median": float(df["odometer"].median()),
        "share_over_44500": float((df["price"] > 44_500).mean()),
        "corr_price": corr["price"].drop(["price", "log_price"]).round(3).to_dict(),
        "corr_log_price": corr["log_price"].drop(["price", "log_price"]).round(3).to_dict(),
        "median_by_type": med_by_type.round(0).to_dict(),
    }
    with open(RESULTS / "eda_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


def main():
    df = load()
    fig_price_distribution(df)
    _hexbin(df, "age", "vehicle age at listing (years)", "02-price-vs-age")
    _hexbin(df, "odometer", "odometer (miles)", "03-price-vs-odometer")
    fig_brand_medians(df)
    corr = fig_correlations(df)
    fig_boxcox()
    summary_stats(df, corr)


if __name__ == "__main__":
    main()
