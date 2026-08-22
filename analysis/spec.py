"""Model specifications shared across fitting, diagnostics and validation.

Three nested-ish specifications tell the story of the project:

* M1 -- the 2025 project's specification (dollar response), refit on the
  improved sample. Same functional form as the original R model.
* M2 -- identical predictors, but log(price) response (Box-Cox says so)
  plus the drive-wheels variable the original discarded.
* M3 -- M2 plus a quadratic age term; the final model. M2 vs M3 is a
  textbook partial F-test.

Reference levels are the most common category, so every coefficient reads
as 'versus a gas, automatic, clean-title, good-condition Ford sedan (fwd)'.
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

F_M1 = "price ~ age + odo10k + cylinders + " + CAT
F_M2 = "log_price ~ age + odo10k + cylinders + " + CAT + DRIVE
F_M3 = "log_price ~ age + I(age**2) + odo10k + cylinders + " + CAT + DRIVE
# M3 without the manufacturer block, for the brand-effect partial F-test.
F_M3_NOMFR = F_M3.replace("C(manufacturer, Treatment('ford')) + ", "")


def load():
    df = pd.read_parquet(DATA / "cars_clean.parquet")
    df["odo10k"] = df["odometer"] / 10_000
    df["log_price"] = np.log(df["price"])
    return df


def split(df):
    rng = np.random.default_rng(SEED)
    test_mask = rng.random(len(df)) < 0.20
    return df[~test_mask].copy(), df[test_mask].copy()
