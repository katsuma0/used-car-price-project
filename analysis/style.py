"""Shared plotting style for the report figures.

Every figure is rendered twice -- once per theme -- against the exact page
surfaces of the site (light #FFFFFF, dark #121212), so the images blend into
the page in both modes. Chart colors are a small validated palette; series
identity never relies on color alone (single-series charts are titled, the
few two-series charts carry legends).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs" / "figures"
RESULTS = ROOT / "results"
DATA = ROOT / "data"

# Categorical slots (validated against each surface with the dataviz palette
# validator: CVD dE >= 9.2, normal-vision dE >= 26.5, both modes).
THEMES = {
    "light": {
        "surface": "#FFFFFF",
        "ink": "#1A1A1A",        # primary text
        "ink2": "#6E6E6E",       # secondary text
        "muted": "#898781",      # axis/tick labels
        "grid": "#E4E4E4",       # hairline gridlines
        "baseline": "#C3C2B7",   # axis line
        "s1": "#2a78d6",         # blue
        "s2": "#eb6834",         # orange
        "s3": "#1baf7a",         # aqua
        "neg": "#e34948",        # diverging warm pole (red)
        "deemph": "#C9C8C2",     # de-emphasis gray for context marks
        "seq": ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec",
                "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab",
                "#184f95", "#104281", "#0d366b"],
    },
    "dark": {
        "surface": "#121212",
        "ink": "#E6E6E4",
        "ink2": "#9A9A98",
        "muted": "#898781",
        "grid": "#2B2B2B",
        "baseline": "#383835",
        "s1": "#3987e5",
        "s2": "#d95926",
        "s3": "#199e70",
        "neg": "#e66767",
        "deemph": "#4A4A48",
        "seq": ["#0d366b", "#104281", "#184f95", "#1c5cab", "#256abf",
                "#2a78d6", "#3987e5", "#5598e7", "#6da7ec", "#86b6ef",
                "#9ec5f4", "#b7d3f6", "#cde2fb"],
    },
}


def seq_cmap(t, start=0):
    """One-hue sequential colormap from the theme's blue ramp.

    In dark mode the ramp is reversed so that 'more' is always the step
    farther from the surface (darker on light, lighter on dark).
    """
    return LinearSegmentedColormap.from_list("seq", t["seq"][start:])


def apply_theme(t):
    plt.rcParams.update({
        "figure.facecolor": t["surface"],
        "axes.facecolor": t["surface"],
        "savefig.facecolor": t["surface"],
        "text.color": t["ink"],
        "axes.labelcolor": t["ink2"],
        "axes.edgecolor": t["baseline"],
        "xtick.color": t["muted"],
        "ytick.color": t["muted"],
        "xtick.labelcolor": t["ink2"],
        "ytick.labelcolor": t["ink2"],
        "axes.grid": True,
        "grid.color": t["grid"],
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.linewidth": 0.8,
        "axes.titlesize": 12,
        "axes.titleweight": "semibold",
        "axes.titlecolor": t["ink"],
        "axes.titlepad": 12,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "legend.labelcolor": t["ink"],
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.18,
        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
    })


def each_theme():
    """Yield (name, tokens) applying rcParams per theme."""
    for name, t in THEMES.items():
        apply_theme(t)
        yield name, t


def save(fig, theme_name, stem):
    out = FIG_DIR / theme_name / f"{stem}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def despine_left_ticks(ax):
    ax.tick_params(length=0)


def dollars(x, _pos=None):
    if abs(x) >= 1000:
        return f"${x/1000:,.0f}k"
    return f"${x:,.0f}"
