"""Export the final model as a JSON bundle the browser predictor uses.

The model is linear in log(price), so a prediction is a dot product the
page can do in a few lines of JavaScript: intercept + numeric terms +
one coefficient per chosen category level, exponentiated and corrected
by Duan's smearing factor. The 95% range uses the residual SE alone --
with ~102k training rows the leverage part of the prediction variance is
typically below 0.2% (about 1% for the rarest feature combinations) and
is ignored.

The bundle also carries check vectors: cars priced here by statsmodels,
which scripts/test_predictor.mjs re-prices with the same JSON in Node to
prove the JavaScript math matches the Python model.
"""

import json

import numpy as np
import statsmodels.formula.api as smf

from spec import F_M4, load, split
from style import ROOT
from validate import avg_state_adjustment

STATE_NAMES = {
    "al": "alabama", "ak": "alaska", "az": "arizona", "ar": "arkansas",
    "ca": "california", "co": "colorado", "ct": "connecticut",
    "dc": "washington dc", "de": "delaware", "fl": "florida",
    "ga": "georgia", "hi": "hawaii", "ia": "iowa", "id": "idaho",
    "il": "illinois", "in": "indiana", "ks": "kansas", "ky": "kentucky",
    "la": "louisiana", "ma": "massachusetts", "md": "maryland",
    "me": "maine", "mi": "michigan", "mn": "minnesota", "mo": "missouri",
    "ms": "mississippi", "mt": "montana", "nc": "north carolina",
    "nd": "north dakota", "ne": "nebraska", "nh": "new hampshire",
    "nj": "new jersey", "nm": "new mexico", "nv": "nevada",
    "ny": "new york", "oh": "ohio", "ok": "oklahoma", "or": "oregon",
    "pa": "pennsylvania", "ri": "rhode island", "sc": "south carolina",
    "sd": "south dakota", "tn": "tennessee", "tx": "texas", "ut": "utah",
    "va": "virginia", "vt": "vermont", "wa": "washington",
    "wi": "wisconsin", "wv": "west virginia", "wy": "wyoming",
}

CAT_VARS = {
    "manufacturer": ("manufacturer", "ford"),
    "type": ("type", "sedan"),
    "cylinders_cat": ("cylinders_cat", "4"),
    "fuel": ("fuel", "gas"),
    "condition": ("condition", "good"),
    "title_status": ("title_status", "clean"),
    "transmission": ("transmission", "automatic"),
    "drive": ("drive", "fwd"),
    "state": ("state", "ca"),
}


def term_level(term):
    """'C(type, Treatment('sedan'))[T.SUV]' -> ('type', 'SUV')."""
    var = term.split("C(", 1)[1].split(",")[0]
    level = term.split("[T.", 1)[1].rstrip("]")
    return var, level


def main():
    df = load()
    train, test = split(df)
    m4 = smf.ols(F_M4, data=train).fit()
    smear = float(np.mean(np.exp(m4.resid)))
    s = float(np.sqrt(m4.mse_resid))
    state_adj = avg_state_adjustment(m4, train)

    cats = {var: {} for var in CAT_VARS}
    numeric = {}
    intercept = 0.0
    for term, beta in m4.params.items():
        if term == "Intercept":
            intercept = float(beta)
        elif term.startswith("C("):
            var, level = term_level(term)
            cats[var][level] = float(beta)
        elif term == "I(age ** 2)":
            numeric["age2"] = float(beta)
        else:
            numeric[term] = float(beta)
    for var, (_, ref) in CAT_VARS.items():
        cats[var][ref] = 0.0

    # level order: by training frequency, 'not stated' last
    order = {}
    for var in CAT_VARS:
        counts = train[var].value_counts()
        levels = [lv for lv in counts.index if lv in cats[var]]
        levels.sort(key=lambda lv: (lv == "not stated", -counts[lv]))
        order[var] = levels

    bundle = {
        "meta": {
            "trained_on": f"{len(train):,} craigslist listings, april-may 2021",
            "train_n": int(len(train)),
            "posting_year": 2021,
            "price_window": [1000, 125000],
            "age_range": [0, 25],
            "odometer_range": [100, 400000],
        },
        "intercept": intercept,
        "numeric": numeric,         # age, age2, odo10k
        "categories": cats,         # var -> level -> beta (reference = 0)
        "level_order": order,
        "state_names": STATE_NAMES,
        "avg_state_adjustment": state_adj,
        "resid_se": s,
        "smear": smear,
    }

    # ---- check vectors straight from statsmodels ----
    checks = []
    samples = [
        {"age": 6, "odo10k": 9.0, "cylinders_cat": "4", "manufacturer": "toyota",
         "condition": "good", "fuel": "gas", "title_status": "clean",
         "transmission": "automatic", "type": "sedan", "drive": "fwd",
         "state": "ca"},
        {"age": 2, "odo10k": 2.5, "cylinders_cat": "8", "manufacturer": "ram",
         "condition": "not stated", "fuel": "diesel", "title_status": "clean",
         "transmission": "automatic", "type": "pickup", "drive": "4wd",
         "state": "tx"},
        {"age": 13, "odo10k": 5.3, "cylinders_cat": "8", "manufacturer": "lexus",
         "condition": "excellent", "fuel": "gas", "title_status": "clean",
         "transmission": "automatic", "type": "sedan", "drive": "rwd",
         "state": "or"},
        {"age": 10, "odo10k": 15.0, "cylinders_cat": "not stated",
         "manufacturer": "honda", "condition": "fair", "fuel": "gas",
         "title_status": "rebuilt", "transmission": "manual", "type": "coupe",
         "drive": "not stated", "state": "fl"},
        {"age": 4, "odo10k": 3.0, "cylinders_cat": "not stated",
         "manufacturer": "tesla", "condition": "like new", "fuel": "electric",
         "title_status": "clean", "transmission": "automatic", "type": "sedan",
         "drive": "rwd", "state": "wa"},
    ]
    import pandas as pd
    sdf = pd.DataFrame(samples)
    psf = m4.get_prediction(sdf).summary_frame(alpha=0.05)
    for row, (_, p) in zip(samples, psf.iterrows()):
        checks.append({
            "inputs": row,
            "log_mean": float(p["mean"]),
            "price": float(np.exp(p["mean"]) * smear),
            "pi_lo": float(np.exp(p["obs_ci_lower"])),
            "pi_hi": float(np.exp(p["obs_ci_upper"])),
        })
    bundle["checks"] = checks

    # ---- a sample of real training listings for the page's regression
    # chart. Categorical columns are stored as indexes into level_order,
    # so the page can compute each listing's partial residual: its log
    # price with every term except the plotted one swapped for the
    # visitor's car, which makes the dots scatter around the model line.
    rng = np.random.default_rng(138)
    pick = train.iloc[rng.choice(len(train), 400, replace=False)]
    sample = {
        "age": pick["age"].astype(int).tolist(),
        "odo10k": pick["odo10k"].round(3).tolist(),
        "log_price": pick["log_price"].round(4).tolist(),
    }
    for var in CAT_VARS:
        idx = {lv: i for i, lv in enumerate(order[var])}
        sample[var] = [idx[v] for v in pick[var]]
    bundle["sample"] = sample

    out = ROOT / "docs" / "data" / "predictor.json"
    with open(out, "w") as f:
        json.dump(bundle, f)
    print(f"wrote {out} ({out.stat().st_size/1024:.0f} KB)")
    print("resid_se:", round(s, 4), "smear:", round(smear, 4),
          "avg state adj:", round(state_adj, 4))
    for c in checks:
        print(f"  check: {c['inputs']['manufacturer']} {c['inputs']['type']}"
              f" -> ${c['price']:,.0f} [{c['pi_lo']:,.0f}-{c['pi_hi']:,.0f}]")


if __name__ == "__main__":
    main()
