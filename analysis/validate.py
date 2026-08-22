"""Honest out-of-sample evaluation of the models.

* 80/20 train/test split (seed 138, as in the 2025 project).
* 5-fold cross-validation on the training split, all metrics in dollars so
  the dollar and log models can be compared on the same footing.
* Log-model dollar predictions use Duan's smearing estimator (a plain
  exp(fitted) back-transform is biased low).
* 95% prediction intervals from the log model, exponentiated, with their
  empirical coverage measured on the held-out set.
* The three Autotrader cars from the 2025 write-up, re-scored.
"""

import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from spec import F_M1, F_M2, F_M3, SEED, load, split
from style import RESULTS


def dollar_metrics(actual, pred):
    err = pred - actual
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "medae": float(np.median(np.abs(err))),
        "mape": float(np.mean(np.abs(err) / actual) * 100),
        "r2": float(1 - np.sum(err ** 2) / np.sum((actual - actual.mean()) ** 2)),
    }


def predict_dollars(res, newdata, log_model):
    if not log_model:
        return res.predict(newdata)
    smear = float(np.mean(np.exp(res.resid)))
    return np.exp(res.predict(newdata)) * smear


def main():
    df = load()
    train, test = split(df)

    fits = {
        "M1 dollar (2025 spec)": (smf.ols(F_M1, data=train).fit(), False),
        "M2 log(price) + drive": (smf.ols(F_M2, data=train).fit(), True),
        "M3 final (+ age^2)": (smf.ols(F_M3, data=train).fit(), True),
    }

    # ---- held-out test metrics, dollar space ----
    test_metrics = {}
    for name, (res, is_log) in fits.items():
        pred = predict_dollars(res, test, is_log)
        test_metrics[name] = dollar_metrics(test["price"].to_numpy(),
                                            np.asarray(pred))

    # ---- 5-fold CV on the training split ----
    rng = np.random.default_rng(SEED)
    fold = rng.integers(0, 5, len(train))
    cv = {name: [] for name in fits}
    for k in range(5):
        tr, va = train[fold != k], train[fold == k]
        for name, (_, is_log) in fits.items():
            formula = {"M1 dollar (2025 spec)": F_M1,
                       "M2 log(price) + drive": F_M2,
                       "M3 final (+ age^2)": F_M3}[name]
            res = smf.ols(formula, data=tr).fit()
            pred = predict_dollars(res, va, is_log)
            cv[name].append(dollar_metrics(va["price"].to_numpy(),
                                           np.asarray(pred)))
    cv_summary = {
        name: {m: float(np.mean([f[m] for f in folds]))
               for m in ["rmse", "mae", "mape", "r2"]}
        for name, folds in cv.items()
    }

    # ---- held-out R^2 on the log scale for the final model ----
    m3 = fits["M3 final (+ age^2)"][0]
    lp = m3.predict(test)
    ly = test["log_price"].to_numpy()
    log_r2_test = float(1 - np.sum((ly - lp) ** 2)
                        / np.sum((ly - ly.mean()) ** 2))

    sf = m3.get_prediction(test).summary_frame(alpha=0.05)
    lo, hi = np.exp(sf["obs_ci_lower"]), np.exp(sf["obs_ci_upper"])
    covered = ((test["price"].to_numpy() >= lo.to_numpy())
               & (test["price"].to_numpy() <= hi.to_numpy()))
    quartile = pd.qcut(np.exp(sf["mean"].to_numpy()), 4,
                       labels=["q1 cheapest", "q2", "q3", "q4 priciest"])
    pi = {
        "nominal": 0.95,
        "empirical_coverage": float(covered.mean()),
        "median_width_ratio": float(np.median(hi.to_numpy() / lo.to_numpy())),
        "coverage_by_predicted_quartile": {
            str(q): float(covered[quartile == q].mean())
            for q in quartile.categories
        },
    }

    # ---- the three Autotrader cars from the 2025 write-up ----
    # Odometer readings converted to miles (the 2025 code accidentally fed
    # the Corolla's kilometre reading straight in as miles).
    cars = pd.DataFrame([
        {"label": "2015 Toyota Corolla", "actual": 10048, "age": 10,
         "odometer": 81822, "cylinders": 4, "manufacturer": "toyota",
         "condition": "good", "fuel": "gas", "title_status": "clean",
         "transmission": "automatic", "type": "sedan", "drive": "fwd",
         "old_pred": 11236},
        {"label": "2022 Toyota RAV4", "actual": 20944, "age": 3,
         "odometer": 55910, "cylinders": 4, "manufacturer": "toyota",
         "condition": "good", "fuel": "gas", "title_status": "clean",
         "transmission": "automatic", "type": "SUV", "drive": "4wd",
         "old_pred": 23754},
        {"label": "2009 Lexus IS F", "actual": 29332, "age": 16,
         "odometer": 50952, "cylinders": 8, "manufacturer": "lexus",
         "condition": "good", "fuel": "gas", "title_status": "clean",
         "transmission": "automatic", "type": "sedan", "drive": "rwd",
         "old_pred": 20299},
    ])
    cars["odo10k"] = cars["odometer"] / 10_000
    # the 2025 model's error, recomputed from its published predictions
    # (the 2025 write-up's own Corolla percentage divided by a mistyped
    # actual price, so the figure here differs slightly from it)
    cars["old_err_pct"] = (cars["old_pred"] - cars["actual"]).abs() / cars["actual"] * 100
    smear = float(np.mean(np.exp(m3.resid)))
    csf = m3.get_prediction(cars).summary_frame(alpha=0.05)
    cars["pred"] = np.exp(csf["mean"]) * smear
    cars["pi_lo"] = np.exp(csf["obs_ci_lower"])
    cars["pi_hi"] = np.exp(csf["obs_ci_upper"])
    cars["err_pct"] = (cars["pred"] - cars["actual"]).abs() / cars["actual"] * 100
    cars["in_pi"] = cars["actual"].between(cars["pi_lo"], cars["pi_hi"])
    cars_out = cars.drop(columns=["odo10k"]).to_dict(orient="records")

    # ---- the same three archetypes, scored out of sample on 2021 data ----
    # Scoring 2025 listings with a 2021-market model confounds the model
    # with four years of market drift, so the report also scores the same
    # three archetypes against 2021 listings. The Corolla and RAV4 come
    # from the held-out test split (selected by content, not row position,
    # so a cleaning change can't silently swap the cars). The dataset's
    # only Lexus IS F sits on the training side of the split, so it is
    # scored by refitting the model without it -- a leave-one-out
    # prediction, out of sample by construction.
    archetypes = [
        ("2015 Toyota Corolla LE",
         (test["model"] == "corolla le") & (test["year"] == 2015)
         & (test["price"] == 9990)),
        ("2017 Toyota RAV4",
         (test["model"] == "rav4") & (test["year"] == 2017)
         & (test["price"] == 23991)),
    ]
    rows = []
    for label, mask in archetypes:
        sel = test[mask]
        assert len(sel) == 1, f"expected exactly one match for {label}, got {len(sel)}"
        rows.append(sel.assign(label=label, loo=False))

    isf = df[(df["model"] == "isf") & (df["manufacturer"] == "lexus")]
    assert len(isf) == 1, f"expected exactly one IS F, got {len(isf)}"
    assert isf.index[0] in train.index, "IS F expected in the training split"
    rows.append(isf.assign(label="2008 Lexus IS F", loo=True))
    held = pd.concat(rows)

    m3_loo = smf.ols(F_M3, data=train.drop(index=isf.index)).fit()
    smear_loo = float(np.mean(np.exp(m3_loo.resid)))

    for is_loo, res, sm in [(False, m3, smear), (True, m3_loo, smear_loo)]:
        part = held[held["loo"] == is_loo]
        if part.empty:
            continue
        psf = res.get_prediction(part).summary_frame(alpha=0.05)
        held.loc[part.index, "pred"] = np.exp(psf["mean"].to_numpy()) * sm
        held.loc[part.index, "pi_lo"] = np.exp(psf["obs_ci_lower"].to_numpy())
        held.loc[part.index, "pi_hi"] = np.exp(psf["obs_ci_upper"].to_numpy())
    held["err_pct"] = (held["pred"] - held["price"]).abs() / held["price"] * 100
    held["in_pi"] = held["price"].between(held["pi_lo"], held["pi_hi"])
    held_out = held[["label", "year", "model", "price", "odometer",
                     "condition", "age", "loo", "pred", "pi_lo", "pi_hi",
                     "err_pct", "in_pi"]].to_dict(orient="records")

    # ---- depreciation curve: predicted price of the median car by age ----
    base = {"odo10k": None, "cylinders": 4, "manufacturer": "toyota",
            "condition": "good", "fuel": "gas", "title_status": "clean",
            "transmission": "automatic", "type": "sedan", "drive": "fwd"}
    ages = np.arange(0, 26)
    med_odo_by_age = train.groupby("age")["odo10k"].median()
    curve = pd.DataFrame([{**base, "age": a,
                           "odo10k": float(med_odo_by_age.get(a, np.nan))}
                          for a in ages]).dropna(subset=["odo10k"])
    psf = m3.get_prediction(curve).summary_frame(alpha=0.05)
    curve["pred"] = np.exp(psf["mean"]) * smear
    curve["lo"] = np.exp(psf["mean_ci_lower"]) * smear
    curve["hi"] = np.exp(psf["mean_ci_upper"]) * smear

    with open(RESULTS / "validation.json", "w") as f:
        json.dump({"test_metrics": test_metrics, "cv": cv_summary,
                   "log_r2_test_m3": log_r2_test,
                   "prediction_intervals": pi, "smearing_factor": smear,
                   "example_cars": cars_out, "held_out_cars": held_out},
                  f, indent=2, default=str)
    curve.to_csv(RESULTS / "depreciation_curve.csv", index=False)

    print(json.dumps(test_metrics, indent=2))
    print("CV:", json.dumps(cv_summary, indent=2))
    print("PI:", json.dumps(pi, indent=2))
    print(cars[["label", "actual", "pred", "pi_lo", "pi_hi",
                "err_pct", "old_err_pct", "in_pi"]].round(0).to_string())
    print(held[["label", "price", "pred", "pi_lo", "pi_hi",
                "err_pct", "in_pi"]].round(0).to_string())


if __name__ == "__main__":
    main()
