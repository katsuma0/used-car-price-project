"""Residual and influence diagnostics figures for the fitted models."""

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

from style import RESULTS, dollars, each_theme, save

N_PTS = 6000  # plotted points per panel (full data drives every statistic)


def _scatter(ax, x, y, t, alpha=0.35):
    ax.plot(x, y, "o", markersize=2.4, color=t["s1"], alpha=alpha,
            markeredgewidth=0)


def _qq(ax, sr, t):
    osm, osr = stats.probplot(sr, dist="norm", fit=False)
    _scatter(ax, osm, osr, t)
    lim = [min(osm.min(), osr.min()), max(osm.max(), osr.max())]
    ax.plot(lim, lim, color=t["ink"], linewidth=1.2)
    ax.set_xlabel("theoretical quantiles")


def _load_diag(name):
    path = RESULTS / name
    if not path.exists():
        raise SystemExit(
            f"{path} not found -- run model.py first (it writes the "
            "residual/influence arrays these figures plot)")
    return pd.read_parquet(path)


def fig_raw_vs_log():
    d1 = _load_diag("diag_m1.parquet")
    d3 = _load_diag("diag_m4.parquet")
    rng = np.random.default_rng(7)
    i1 = rng.choice(len(d1), N_PTS, replace=False)
    i3 = rng.choice(len(d3), N_PTS, replace=False)
    for name, t in each_theme():
        fig, axes = plt.subplots(2, 2, figsize=(9.4, 7.6))
        # row 1: M1 (dollar response)
        ax = axes[0, 0]
        _scatter(ax, d1["fitted"].iloc[i1], d1["resid"].iloc[i1], t)
        ax.axhline(0, color=t["ink"], linewidth=1)
        ax.yaxis.set_major_formatter(mtick.FuncFormatter(dollars))
        ax.xaxis.set_major_formatter(mtick.FuncFormatter(dollars))
        ax.set_title("M1 (price in dollars): residuals vs fitted")
        ax.set_xlabel("fitted value ($)")
        ax.set_ylabel("residual")
        s1 = (d1["resid"] / d1["resid"].std()).iloc[i1]
        ax = axes[0, 1]
        _qq(ax, s1.to_numpy(), t)
        ax.set_title("M1: normal Q-Q")
        ax.set_ylabel("standardized residuals")
        # row 2: M3 (log response)
        ax = axes[1, 0]
        _scatter(ax, d3["fitted"].iloc[i3], d3["resid"].iloc[i3], t)
        ax.axhline(0, color=t["ink"], linewidth=1)
        ax.set_title("M4 (log price): residuals vs fitted")
        ax.set_xlabel("fitted value (log price)")
        ax.set_ylabel("residual (log units)")
        ax = axes[1, 1]
        _qq(ax, d3["student"].iloc[i3].to_numpy(), t)
        ax.set_title("M4: normal Q-Q")
        ax.set_ylabel("studentized residuals")
        for ax in axes.flat:
            ax.tick_params(length=0)
        fig.tight_layout(h_pad=2.4)
        save(fig, name, "07-residuals-raw-vs-log")


def fig_final_diagnostics():
    d3 = _load_diag("diag_m4.parquet")
    rng = np.random.default_rng(7)
    i3 = rng.choice(len(d3), N_PTS, replace=False)
    s = d3.iloc[i3]
    for name, t in each_theme():
        fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
        # scale-location
        ax = axes[0]
        _scatter(ax, s["fitted"], np.sqrt(np.abs(s["student"])), t)
        # lowess-ish rolling median for the trend
        srt = s.sort_values("fitted")
        roll = np.sqrt(np.abs(srt["student"])).rolling(400, center=True,
                                                       min_periods=100).median()
        ax.plot(srt["fitted"], roll, color=t["s2"], linewidth=2)
        ax.set_title("scale-location")
        ax.set_xlabel("fitted value (log price)")
        ax.set_ylabel("sqrt(|studentized residual|)")
        # leverage vs residual with Cook's distance
        ax = axes[1]
        _scatter(ax, s["leverage"], s["student"], t)
        for b in (-3, 3):
            ax.axhline(b, color=t["baseline"], linewidth=1)
        ax.annotate("±3", xy=(1, 3), xycoords=("axes fraction", "data"),
                    xytext=(-14, 4), textcoords="offset points",
                    color=t["ink2"], fontsize=9)
        ax.set_ylim(s["student"].min() - 0.5, s["student"].max() + 0.5)
        ax.set_title(f"residuals vs leverage (max Cook's D = {d3['cooks'].max():.4f})")
        ax.set_xlabel("leverage")
        ax.set_ylabel("studentized residual")
        for ax in axes:
            ax.tick_params(length=0)
        fig.tight_layout()
        save(fig, name, "08-final-diagnostics")


def main():
    fig_raw_vs_log()
    fig_final_diagnostics()


if __name__ == "__main__":
    main()
