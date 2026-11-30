"""Model specifications shared across fitting, diagnostics and validation.

Four specifications tell the story of the project:

* M1 -- the 2025 project's specification (dollar response), refit on the
  improved sample. Same functional form as the original R model.
* M2 -- identical predictors, but log(price) response (Box-Cox says so)
  plus the drive-wheels variable the original discarded.
* M3 -- M2 plus a quadratic age term. M2 vs M3 is a textbook partial
  F-test. M1-M3 are fit on the strict complete-case subset (72,120 rows).
* M4 -- the expanded-data model: the full 127k sample (missing condition,
  drive and cylinders become explicit 'not stated' levels; electric cars
  return), plus state fixed effects. Cylinders switch from numeric to
  categorical so 'not stated' can be a level.

Reference levels are the most common category, so every coefficient reads
as 'versus a gas, automatic, clean-title, good-condition Ford sedan (fwd)
in California'.

The split keeps every complete-case row's original train/test assignment
(the seed-138 draw over the 72,120-row subset in its original order) and
assigns the recovered rows with a fresh seed-138 draw of their own. M1-M3
therefore reproduce their published numbers exactly, and M4 never trains
on the legacy test rows, so M3 and M4 can be compared on the same
held-out listings without leakage.
"""

import numpy as np
import pandas as pd

from style import DATA

SEED = 138  # same seed the 2025 project used

CAT = (
    "C(manufacturer, Treatment('ford'))"
    " + C(condition, Treatment('good'))"
    " + C(fuel, Treatment('gas'))"
    " + C(title_status, Treatment('clean'))"
    " + C(transmission, Treatment('automatic'))"
    " + C(type, Treatment('sedan'))"
)
DRIVE = " + C(drive, Treatment('fwd'))"

F_M1 = "price ~ age + odo10k + cylinders_num + " + CAT
F_M2 = "log_price ~ age + odo10k + cylinders_num + " + CAT + DRIVE
F_M3 = "log_price ~ age + I(age**2) + odo10k + cylinders_num + " + CAT + DRIVE
# M3 without the manufacturer block, for the brand-effect partial F-test.
F_M3_NOMFR = F_M3.replace("C(manufacturer, Treatment('ford')) + ", "")

F_M4 = (
    "log_price ~ age + I(age**2) + odo10k"
    " + C(cylinders_cat, Treatment('4')) + " + CAT + DRIVE
    + " + C(state, Treatment('ca'))"
)


def load():
    df = pd.read_parquet(DATA / "cars_clean.parquet")
    df["odo10k"] = df["odometer"] / 10_000
    df["log_price"] = np.log(df["price"])
    return df


def split(df):
    """Train/test split consistent with the legacy (complete-case) split."""
    cc = df["complete_case"].to_numpy()
    legacy_mask = np.random.default_rng(SEED).random(int(cc.sum())) < 0.20
    extra_mask = np.random.default_rng(SEED).random(int((~cc).sum())) < 0.20
    test_mask = np.empty(len(df), dtype=bool)
    test_mask[cc] = legacy_mask
    test_mask[~cc] = extra_mask
    return df[~test_mask].copy(), df[test_mask].copy()


def split_legacy(train, test):
    """The complete-case portion of the split: M1-M3's train/test."""
    return (train[train["complete_case"]].copy(),
            test[test["complete_case"]].copy())
