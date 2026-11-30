"""Data cleaning for the Craigslist used-car listings.

Reads the raw Kaggle export (vehicles.csv, 426,880 rows) and produces the
modeling dataset. Every filter is applied one step at a time and the rows
removed at each step are recorded, so the whole funnel is auditable
(results/attrition.json, rendered as a table in the report).

Cleaning philosophy versus the 2025 version of this project:

* Reposted listings are removed. Craigslist sellers cross-post the same car
  in many regions; 42% of rows are exact duplicates on (year, manufacturer,
  model, price, odometer). Keeping them would count the same car several
  times, violating the independence assumption behind OLS inference.
* The price window is $1,000-$125,000 instead of a $44,500 cap. The old cap
  deleted the entire luxury segment, which is why the old model missed a
  Lexus ISF by 31%. Skewness is handled by modeling log(price), not by
  truncating the right tail.
* Model years are restricted to 1996+ (a rolling 25-year window at posting
  time). Older vehicles are collector cars whose prices appreciate; they
  belong to a different pricing regime than the depreciating market this
  model describes.
"""

import json

import numpy as np
import pandas as pd

from style import DATA, RESULTS

RAW = DATA / "raw" / "vehicles.csv"

USECOLS = [
    "id", "price", "year", "manufacturer", "model", "condition", "cylinders",
    "fuel", "odometer", "title_status", "transmission", "type", "drive",
    "state", "posting_date",
]

PRICE_MIN, PRICE_MAX = 1_000, 125_000
ODO_MIN, ODO_MAX = 100, 400_000
YEAR_MIN = 1996
MIN_PER_MANUFACTURER = 100

MODEL_VARS = [
    "price", "year", "manufacturer", "fuel", "odometer", "title_status",
    "transmission", "type", "state",
]


def main():
    df = pd.read_csv(RAW, usecols=USECOLS)
    steps = []

    def record(step, note, frame):
        prev = steps[-1]["rows"] if steps else len(frame)
        steps.append({"step": step, "note": note, "rows": len(frame),
                      "removed": prev - len(frame)})
        return frame

    record("raw listings", "Kaggle export, April-May 2021 snapshot", df)

    # 1. Cross-region reposts: identical (year, manufacturer, model, price,
    # odometer) is the same physical car posted in several regions. Rows
    # missing any key field are left alone -- a duplicate you can't verify
    # isn't a duplicate.
    dup_key = ["year", "manufacturer", "model", "price", "odometer"]
    complete_key = df[dup_key].notna().all(axis=1)
    df = pd.concat([
        df[complete_key].drop_duplicates(subset=dup_key, keep="first"),
        df[~complete_key],
    ]).sort_index()
    record("de-duplicate reposts",
           "same year/make/model/price/odometer posted in several regions", df)

    # 2. Credible price window. $0 listings are 'call for price'
    # placeholders; a handful of entries are keyboard errors in the
    # billions. Luxury cars up to $125k stay in.
    df = df[df["price"].between(PRICE_MIN, PRICE_MAX)]
    record("price $1,000-$125,000",
           "removes placeholder $0 ads and data-entry errors", df)

    # 3. Credible odometer window.
    df = df[df["odometer"].between(ODO_MIN, ODO_MAX)]
    record("odometer 100-400,000 mi",
           "removes zero/blank readings and million-mile typos", df)

    # 4. Modern market scope: model year 1996+.
    df = df[df["year"] >= YEAR_MIN]
    record("model year 1996 or newer",
           "collector cars appreciate; out of scope for a depreciation model", df)

    # 5. Vehicle age at posting. Listings are from 2021; a handful of
    # next-model-year cars come out at age -1, clipped to 0.
    posting_year = pd.to_datetime(
        df["posting_date"], errors="coerce", utc=True, format="ISO8601"
    ).dt.year.fillna(2021)
    df = df.assign(age=(posting_year - df["year"]).clip(lower=0))

    # 6. Cylinders: numeric ('6 cylinders' -> 6; 'other' -> missing) for
    # the legacy models, and a categorical version where missing becomes
    # an explicit 'not stated' level, so those listings stay in the data.
    cyl_num = pd.to_numeric(
        df["cylinders"].str.extract(r"(\d+)", expand=False), errors="coerce")
    df = df.assign(
        cylinders_num=cyl_num,
        cylinders_cat=cyl_num.map(
            lambda v: ("not stated" if pd.isna(v)
                       else "10 or more" if v >= 10 else str(int(v))),
        ),
    )

    # 7. Category scope: levels that carry meaning for a passenger-vehicle
    # price model. Electric is back in scope: EVs were only excluded when
    # a cylinder count was mandatory, and 'not stated' cylinders fixes that.
    df = df[df["fuel"].isin(["gas", "diesel", "hybrid", "electric"])]
    record("fuel in gas/diesel/hybrid/electric",
           "'other' fuel is unlabeled, not a real category", df)

    df = df[df["transmission"].isin(["automatic", "manual"])]
    record("transmission automatic/manual",
           "'other' transmission is unlabeled, not a real category", df)

    df = df[df["title_status"].isin(["clean", "rebuilt", "salvage"])]
    record("title clean/rebuilt/salvage",
           "lien/missing/parts-only listings are not straightforward sales", df)

    df = df[~df["type"].isin(["other", "bus"]) & df["type"].notna()]
    record("known body type (no buses)",
           "unlabeled body types dropped; buses are not passenger cars", df)

    df = df[df["manufacturer"] != "harley-davidson"]
    record("no motorcycles",
           "harley-davidson rows are motorcycles in a car dataset", df)

    # 'land rover' and 'rover' are the same brand in this export.
    df = df.assign(manufacturer=df["manufacturer"].replace({"land rover": "rover"}))

    # 8. Keep listings that are missing condition, drive wheels or the
    # cylinder count: those become explicit 'not stated' levels instead of
    # dropped rows. A legacy flag marks the strict complete-case subset the
    # earlier models (M1-M3) were fit on, so they stay reproducible.
    df = df.assign(
        complete_case=(df["condition"].notna() & df["drive"].notna()
                       & df["cylinders_num"].notna()
                       & (df["fuel"] != "electric")),
        condition=df["condition"].fillna("not stated"),
        drive=df["drive"].fillna("not stated"),
    )
    df = df.dropna(subset=MODEL_VARS)
    record("required fields present",
           "price, year, brand, odometer, fuel, title, transmission, body "
           "type; condition/drive/cylinders may be 'not stated'", df)

    # 9. Manufacturers with too few listings to estimate a brand effect.
    counts = df["manufacturer"].value_counts()
    small = counts[counts < MIN_PER_MANUFACTURER].sort_index()
    df = df[~df["manufacturer"].isin(small.index)]
    record(f"manufacturers with {MIN_PER_MANUFACTURER}+ listings",
           "dropped: " + ", ".join(f"{m} ({n})" for m, n in small.items()), df)

    df = df.drop(columns=["posting_date"]).reset_index(drop=True)

    out = DATA / "cars_clean.parquet"
    df.to_parquet(out, index=False)

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "attrition.json", "w") as f:
        json.dump(steps, f, indent=2)

    print(f"clean rows: {len(df):,}  (complete-case subset: {int(df['complete_case'].sum()):,})")
    print(pd.DataFrame(steps).to_string(index=False))
    print("\nmanufacturers:", df["manufacturer"].nunique())
    print("age range:", df["age"].min(), "-", df["age"].max())
    print("fuel:", df["fuel"].value_counts().to_dict())
    print("cylinders_cat:", df["cylinders_cat"].value_counts().to_dict())
    print("condition:", df["condition"].value_counts().to_dict())
    print("drive:", df["drive"].value_counts().to_dict())
    print("states:", df["state"].nunique(), "min state n:",
          int(df["state"].value_counts().min()))
    return df


if __name__ == "__main__":
    main()
