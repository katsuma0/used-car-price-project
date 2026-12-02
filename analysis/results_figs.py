"""Result figures: predictions, effects, model comparison, examples."""

import json

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from spec import F_M4, load, split
from style import RESULTS, dollars, each_theme, save, seq_cmap


def fig_actual_vs_predicted():
    df = load()
    train, test = split(df)
    m4 = smf.ols(F_M4, data=train).fit()
    smear = float(np.mean(np.exp(m4.resid)))
    pred = np.exp(m4.predict(test)) * smear
    actual = test["price"].to_numpy()
    for name, t in each_theme():
        fig, ax = plt.subplots(figsize=(7.0, 6.4))
        hb = ax.hexbin(pred, actual, gridsize=52, cmap=seq_cmap(t), mincnt=1,
                       xscale="log", yscale="log", linewidths=0.2,
                       edgecolors=t["surface"])
        lim = [1000, 140_000]
        ax.plot(lim, lim, color=t["ink"], linewidth=1.2)
        ax.annotate("predicted = actual", xy=(90_000, 90_000), xytext=(-14, 4),
                    textcoords="offset points", color=t["ink"], fontsize=9.5,
                    ha="right", rotation=45, rotation_mode="anchor")
        ax.set_xlim(lim); ax.set_ylim(lim)
        ticks = [1000, 3000, 10_000, 30_000, 100_000]
        ax.set_xticks(ticks); ax.set_yticks(ticks)
        ax.xaxis.set_major_formatter(mtick.FuncFormatter(dollars))
        ax.yaxis.set_major_formatter(mtick.FuncFormatter(dollars))
        ax.set_xlabel("predicted price (held-out listings)")
        ax.set_ylabel("actual asking price")
        ax.set_aspect("equal")
        ax.tick_params(length=0)
        cb = fig.colorbar(hb, ax=ax, pad=0.02, aspect=30, shrink=0.9)
        cb.set_label("listings", color=t["ink2"])
        cb.ax.tick_params(color=t["muted"], labelcolor=t["ink2"], length=0)
        cb.outline.set_visible(False)
        save(fig, name, "09-actual-vs-predicted")


NICE = {
    "condition: excellent": "condition: excellent",
    "condition: like new": "condition: like new",
    "condition: new": "condition: new",
    "condition: fair": "condition: fair",
    "condition: salvage": "condition: salvage",
    "fuel: diesel": "diesel (vs gas)",
    "fuel: hybrid": "hybrid (vs gas)",
    "title_status: rebuilt": "rebuilt title",
    "title_status: salvage": "salvage title",
    "transmission: manual": "manual transmission",
    "type: convertible": "convertible (vs sedan)",
    "type: coupe": "coupe (vs sedan)",
    "type: offroad": "off-road (vs sedan)",
    "type: pickup": "pickup (vs sedan)",
    "type: truck": "truck (vs sedan)",
    "type: SUV": "SUV (vs sedan)",
    "type: van": "van (vs sedan)",
    "type: mini-van": "mini-van (vs sedan)",
    "type: wagon": "wagon (vs sedan)",
    "type: hatchback": "hatchback (vs sedan)",
    "drive: 4wd": "4wd (vs fwd)",
    "drive: rwd": "rwd (vs fwd)",
    "drive: not stated": "drive not stated",
    "condition: not stated": "condition not stated",
    "fuel: electric": "electric (vs gas)",
    "cylinders_cat: 3": "3 cylinders (vs 4)",
    "cylinders_cat: 5": "5 cylinders (vs 4)",
    "cylinders_cat: 6": "6 cylinders (vs 4)",
    "cylinders_cat: 8": "8 cylinders (vs 4)",
    "cylinders_cat: 10 or more": "10+ cylinders (vs 4)",
    "cylinders_cat: not stated": "cylinders not stated",
    "odo10k": "per 10,000 miles",
}


def load_coefs():
    c = pd.read_csv(RESULTS / "coefs_final.csv")
    c["term"] = (c["term"].str.replace(r"C\((\w+).*T\.", r"\1: ", regex=True)
                 .str.rstrip("]"))
    return c


def _effect_dots(rows, stem, title, xlabel, figsize):
    for name, t in each_theme():
        fig, ax = plt.subplots(figsize=figsize)
        y = np.arange(len(rows))
        pos = rows["pct_beta"] >= 0
        colors = np.where(pos, t["s1"], t["neg"])
        ax.hlines(y, rows["pct_ci_lo"], rows["pct_ci_hi"],
                  color=colors, linewidth=2, alpha=0.55)
        ax.scatter(rows["pct_beta"], y, s=46, c=colors, zorder=3,
                   edgecolors=t["surface"], linewidths=1.5)
        ax.axvline(0, color=t["baseline"], linewidth=1)
        ax.set_yticks(y, rows["label"], fontsize=9.5)
        ax.xaxis.set_major_formatter(mtick.PercentFormatter())
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
        ax.tick_params(length=0)
        ax.margins(y=0.02)
        if title:
            ax.set_title(title, loc="left")
        save(fig, name, stem)


def fig_key_effects(c):
    keep = [k for k in NICE if k in set(c["term"])]
    rows = c[c["term"].isin(keep)].copy()
    rows["label"] = rows["term"].map(NICE)
    rows = rows.sort_values("pct_beta")
    _effect_dots(rows, "10-key-effects", "",
                 "effect on price, holding everything else fixed (95% CI)",
                 (8.6, 7.6))


STORY = {
    "fuel: diesel": "diesel engine (vs gas)",
    "type: offroad": "off-roader (vs sedan)",
    "type: truck": "truck (vs sedan)",
    "type: convertible": "convertible (vs sedan)",
    "type: pickup": "pickup (vs sedan)",
    "drive: 4wd": "four-wheel drive (vs front)",
    "type: coupe": "coupe (vs sedan)",
    "transmission: manual": "manual transmission",
    "type: SUV": "suv (vs sedan)",
    "cylinders_cat: 8": "8 cylinders (vs 4)",
    "odo10k": "every 10,000 miles",
    "title_status: rebuilt": "rebuilt title",
    "condition: fair": '"fair" condition (vs good)',
}


def fig_key_effects_story(c):
    """A trimmed, larger-type version of the effects chart for the short
    story page: the headline effects only, plain labels."""
    rows = c[c["term"].isin(STORY)].copy()
    rows["label"] = rows["term"].map(STORY)
    # age enters through two terms; show the year-one effect directly
    age = float(c.loc[c["term"] == "age", "beta"].iloc[0])
    age2 = float(c.loc[c["term"] == "I(age ** 2)", "beta"].iloc[0])
    yr1 = (np.exp(age + age2) - 1) * 100
    rows = pd.concat([rows, pd.DataFrame([{
        "label": "each year of age (when new)",
        "pct_beta": yr1, "pct_ci_lo": yr1, "pct_ci_hi": yr1}])],
        ignore_index=True)
    rows = rows.sort_values("pct_beta")
    for name, t in each_theme():
        fig, ax = plt.subplots(figsize=(8.6, 5.6))
        y = np.arange(len(rows))
        pos = rows["pct_beta"] >= 0
        colors = np.where(pos, t["s1"], t["neg"])
        ax.hlines(y, rows["pct_ci_lo"], rows["pct_ci_hi"],
                  color=colors, linewidth=2, alpha=0.55)
        ax.scatter(rows["pct_beta"], y, s=58, c=colors, zorder=3,
                   edgecolors=t["surface"], linewidths=1.5)
        for yi, (_, r) in zip(y, rows.iterrows()):
            off = 14 if r["pct_beta"] >= 0 else -14
            ax.annotate(f"{r['pct_beta']:+.0f}%", xy=(r["pct_beta"], yi),
                        xytext=(off, 0), textcoords="offset points",
                        va="center", ha="left" if off > 0 else "right",
                        color=t["ink"], fontsize=10)
        ax.axvline(0, color=t["baseline"], linewidth=1)
        ax.set_yticks(y, rows["label"], fontsize=11)
        ax.xaxis.set_major_formatter(mtick.PercentFormatter())
        ax.set_xlabel("effect on asking price, everything else held equal")
        ax.grid(axis="y", visible=False)
        ax.tick_params(length=0)
        ax.margins(y=0.03, x=0.12)
        save(fig, name, "15-key-effects-story")


def fig_brand_effects(c):
    rows = c[c["term"].str.startswith("manufacturer")].copy()
    rows["label"] = rows["term"].str.replace("manufacturer: ", "")
    rows = rows.sort_values("pct_beta")
    _effect_dots(rows, "11-brand-effects", "",
                 "price premium vs an otherwise identical ford (95% CI)",
                 (8.0, 8.2))


def fig_model_comparison():
    with open(RESULTS / "validation.json") as f:
        v = json.load(f)
    names = ["M1 dollar (2025 spec)", "M2 log(price) + drive",
             "M3 final (+ age^2)", "M4 (same held-out listings as M3)"]
    labels = ["M1 · dollars\n(2025 spec)", "M2 · log price\n+ drive",
              "M3 · log price\n+ drive + age²", "M4 · 76% more data\n+ state"]
    mae = [v["test_metrics"][n]["mae"] for n in names]
    medae = [v["test_metrics"][n]["medae"] for n in names]
    for name, t in each_theme():
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
        for ax, vals, ttl in [(axes[0], mae, "mean absolute error"),
                              (axes[1], medae, "median absolute error")]:
            y = np.arange(len(vals))[::-1]
            colors = [t["deemph"], t["deemph"], t["deemph"], t["s1"]]
            ax.barh(y, vals, height=0.52, color=colors)
            for yi, vi in zip(y, vals):
                ax.annotate(f"${vi:,.0f}", xy=(vi, yi), xytext=(6, 0),
                            textcoords="offset points", va="center",
                            color=t["ink"], fontsize=9.5)
            ax.set_yticks(y, labels, fontsize=9)
            ax.set_title(ttl + " (held-out test set)", fontsize=10.5)
            ax.xaxis.set_major_formatter(mtick.FuncFormatter(dollars))
            ax.grid(axis="y", visible=False)
            ax.tick_params(length=0)
            ax.margins(x=0.18)
        fig.tight_layout(w_pad=3)
        save(fig, name, "12-model-comparison")


def fig_depreciation_curve():
    curve = pd.read_csv(RESULTS / "depreciation_curve.csv")
    for name, t in each_theme():
        fig, ax = plt.subplots(figsize=(8.6, 4.2))
        ax.fill_between(curve["age"], curve["lo"], curve["hi"],
                        color=t["s1"], alpha=0.10, linewidth=0)
        ax.plot(curve["age"], curve["pred"], color=t["s1"])
        half = curve[curve["pred"] <= curve["pred"].iloc[0] / 2].iloc[0]
        ax.plot([half["age"]], [half["pred"]], "o", markersize=8,
                color=t["s1"], markeredgecolor=t["surface"], markeredgewidth=1.5)
        ax.annotate(f"half its new-ish value\nby year {half['age']:.0f}",
                    xy=(half["age"], half["pred"]), xytext=(12, 18),
                    textcoords="offset points", color=t["ink"], fontsize=9.5)
        ax.yaxis.set_major_formatter(mtick.FuncFormatter(dollars))
        ax.set_xlabel("vehicle age (years)")
        ax.set_ylabel("predicted asking price")
        ax.set_xlim(0, curve["age"].max())
        ax.set_ylim(0, None)
        ax.tick_params(length=0)
        save(fig, name, "13-depreciation-curve")


def fig_example_cars():
    with open(RESULTS / "validation.json") as f:
        v = json.load(f)
    held = v["held_out_cars"]
    cars = v["example_cars"]
    rows = ([{**h, "actual": h["price"]} for h in held] + list(cars))
    for name, t in each_theme():
        fig, ax = plt.subplots(figsize=(9.0, 4.6))
        y = np.arange(len(rows))[::-1]
        band = "#E4E4E4" if name == "light" else "#4A4A48"
        for yi, r in zip(y, rows):
            ax.hlines(yi, r["pi_lo"], r["pi_hi"], color=band, linewidth=5,
                      zorder=1)
        h_pred = ax.scatter([r["pred"] for r in rows], y, s=64, c=t["s1"],
                            zorder=3, edgecolors=t["surface"], linewidths=1.5,
                            label="model prediction")
        h_act = ax.scatter([r["actual"] for r in rows], y, s=64, c=t["s2"],
                           marker="D", zorder=3, edgecolors=t["surface"],
                           linewidths=1.5, label="actual price")
        ax.set_yticks(y, [r["label"] for r in rows], fontsize=9.5)
        ax.xaxis.set_major_formatter(mtick.FuncFormatter(dollars))
        ax.set_xlabel("price (gray band = 95% prediction interval)")
        ax.grid(axis="y", visible=False)
        ax.tick_params(length=0)
        ax.axhline(2.5, color=t["baseline"], linewidth=1)
        ax.annotate("2021 listings, out of sample", xy=(0.99, 5.6),
                    xycoords=("axes fraction", "data"), ha="right",
                    color=t["ink2"], fontsize=9)
        ax.annotate("2025 Autotrader listings (4 years of market drift)",
                    xy=(0.99, 2.28), xycoords=("axes fraction", "data"),
                    ha="right", color=t["ink2"], fontsize=9)
        ax.legend(loc="lower right", frameon=False)
        ax.margins(y=0.06)
        save(fig, name, "14-example-cars")


def main():
    c = load_coefs()
    fig_actual_vs_predicted()
    fig_key_effects(c)
    fig_key_effects_story(c)
    fig_brand_effects(c)
    fig_model_comparison()
    fig_depreciation_curve()
    fig_example_cars()


if __name__ == "__main__":
    main()
