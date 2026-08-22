# Analyzing and Predicting Used Car Prices, Take Two

A linear regression analysis of ~72,000 de-duplicated Craigslist used-car
listings, rebuilt from my [2025 project](https://github.com/katsuma0/used-car-price-project)
with the full applied-regression toolkit from my McMaster statistics courses
(STATS 3A03, MATH 3MB3).

**Read the write-up: [katsuma.ca/linearregressioncarpriceanalysis](https://katsuma.ca/linearregressioncarpriceanalysis/)**

## What changed since 2025

| | 2025 version | this version |
|---|---|---|
| response | price in dollars | log(price), chosen by Box–Cox |
| duplicate listings | kept | removed (171,428 cross-region reposts) |
| luxury cars | deleted above $44,500 | kept to $125,000 |
| diagnostics | — | residuals, Q–Q, scale-location, leverage, Cook's D, VIF, Breusch–Pagan |
| inference | default standard errors | heteroskedasticity-robust (HC1), nested tests included |
| model choice | one model | three nested models, robust Wald tests, AIC, 5-fold CV |
| uncertainty | one MAE number | 95% prediction intervals, coverage verified out of sample |

Headline results, all on a 14,405-listing held-out test set: R² = 0.78 (log
price), median absolute error $1,835 (the 2025 spec scores $3,032 on
identical data), and 95% prediction intervals that cover 95.3% of held-out
prices.

## Repository layout

```
analysis/
  clean.py          raw CSV -> data/cars_clean.parquet + attrition log
  spec.py           model formulas, train/test split (seed 138)
  model.py          OLS fits, Box-Cox profile, nested tests (robust Wald +
                    classical partial F), VIF, Breusch-Pagan, robust tables
  eda.py            exploratory figures + summary stats
  diagnostics.py    residual / influence figures (reads intermediates
                    written by model.py -- run model.py first)
  validate.py       held-out metrics, cross-validation, interval coverage,
                    the six example cars
  results_figs.py   prediction, effect and comparison figures
  style.py          theme-aware matplotlib style (light + dark variants)
  run_all.py        the whole pipeline, in order
data/
  cars_clean.parquet   the modeling table (ships with the repo)
  raw/                 put vehicles.csv here (gitignored, 1.4 GB)
results/               attrition log, model summaries, coefficient tables,
                       validation metrics (JSON/CSV, all quoted in the report)
docs/                  the report site (GitHub Pages), figures in light + dark
```

## Reproducing

```bash
pip install -r requirements.txt

# full pipeline (needs the raw data):
# download vehicles.csv from
#   https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data
# to data/raw/vehicles.csv, then
cd analysis && python run_all.py

# modeling only (no download needed - uses data/cars_clean.parquet):
cd analysis && python model.py && python validate.py
```

## Data

[Used Cars Dataset](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data)
by Austin Reese (Craigslist listings, April–May 2021 snapshot, 426,880 rows).
The cleaned modeling table (`data/cars_clean.parquet`, 72,120 rows) is
committed so the modeling stages run without the 1.4 GB raw file.
