# Analyzing and Predicting Used Car Prices, Take Two

A linear regression analysis of ~127,000 de-duplicated Craigslist used-car
listings, rebuilt from my [2025 project](https://github.com/katsuma0/used-car-price-project)
with the full applied-regression toolkit from my McMaster statistics courses
(STATS 3A03, MATH 3MB3).

**Read the write-up (and price a car yourself): [katsuma.ca/projects/linearregressioncarpriceanalysis](https://katsuma.ca/projects/linearregressioncarpriceanalysis/)**

## What changed since 2025

| | 2025 version | this version |
|---|---|---|
| response | price in dollars | log(price), chosen by Box–Cox |
| duplicate listings | kept | removed (171,428 cross-region reposts) |
| luxury cars | deleted above $44,500 | kept to $125,000 |
| diagnostics | — | residuals, Q–Q, scale-location, leverage, Cook's D, VIF, Breusch–Pagan |
| inference | default standard errors | heteroskedasticity-robust (HC1), nested tests included |
| missing fields | rows dropped | explicit "not stated" levels — 55,077 listings recovered |
| region | ignored | a fixed effect for every US state + DC |
| model choice | one model | four models, robust Wald tests, AIC, 5-fold CV |
| uncertainty | one MAE number | 95% prediction intervals, coverage verified out of sample |
| delivery | static report | the report + an in-page interactive predictor |

Headline results (November 2026 update, model M4 trained on 101,867
listings): held-out R² = 0.81 (log price), median absolute error $1,801 on
the same held-out cars where the 2025 spec misses by $3,032 — more data
improved every metric — and 95% prediction intervals that cover 95.3% of
25,330 held-out prices. The site's predictor runs this exact model in the
browser from an exported coefficient bundle; `scripts/test_predictor.mjs`
proves the JavaScript math matches statsmodels.

## Repository layout

```
analysis/
  clean.py          raw CSV -> data/cars_clean.parquet + attrition log
  spec.py           model formulas, train/test split (seed 138)
  model.py          OLS fits (M1-M4), Box-Cox profile, nested tests (robust
                    Wald + classical partial F), VIF, Breusch-Pagan
  eda.py            exploratory figures + summary stats
  diagnostics.py    residual / influence figures (reads intermediates
                    written by model.py -- run model.py first)
  validate.py       held-out metrics, cross-validation, interval coverage,
                    the six example cars
  results_figs.py   prediction, effect and comparison figures
  export_predictor.py  coefficient bundle for the in-page predictor
  style.py          theme-aware matplotlib style (light + dark variants)
  run_all.py        the whole pipeline, in order
scripts/
  test_predictor.mjs   Node check: the page's JS math == statsmodels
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
The cleaned modeling table (`data/cars_clean.parquet`, 127,197 rows with a
flag marking the strict 72,120-row complete-case subset) is committed so
the modeling stages run without the 1.4 GB raw file.
