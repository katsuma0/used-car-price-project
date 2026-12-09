# Analyzing and Predicting Used Car Prices

**My project:** a linear regression analysis of Craigslist used-car listings,
written in R Markdown in 2025. The report is `index.html` at the root of this
repo, published at
[katsuma0.github.io/used-car-price-project](https://katsuma0.github.io/used-car-price-project/).

**The interactive version:** [katsuma.ca/projects/linearregressioncarpriceanalysis](https://katsuma.ca/projects/linearregressioncarpriceanalysis/),
a price calculator that shows the regression working as you pick a car.
I used [Claude Code](https://claude.com/claude-code) to build it. It rebuilds
my 2025 model in Python, following the "Future Improvements" section of my
report: model log(price) instead of price, add more variables, and train
on more listings. The Python pipeline in `analysis/` and the site in `docs/`
were written with Claude Code.

## What the rebuilt model changes

| | my 2025 model | interactive version |
|---|---|---|
| response | price in dollars | log(price) |
| listings | complete cases only | 127,197 (missing fields kept as "not stated") |
| luxury cars | removed above $44,500 | kept up to $125,000 |
| features | age, odometer, cylinders, brand, condition, fuel, title, transmission, body type | the same, plus age², drive type and state |
| typical miss on held-out cars | about $3,700 CAD | about $2,200 CAD |

The calculator runs the model in the browser from an exported coefficient
file; `scripts/test_predictor.mjs` checks the JavaScript math matches the
Python fit.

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
docs/                  the interactive calculator site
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
