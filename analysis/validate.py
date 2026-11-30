"""Honest out-of-sample evaluation of the models.

* Train/test split per spec.split: every complete-case row keeps its
  original seed-138 assignment, recovered rows get their own seed-138
  draw. M1-M3 are fit and scored on the complete-case subset exactly as
  before; M4 is fit on the expanded training data and scored both on the
  same held-out listings as M3 (a like-for-like comparison with no
  leakage) and on the full expanded test set (the headline numbers).
* 5-fold cross-validation on the training split, all metrics in dollars.
* Log-model dollar predictions use Duan's smearing estimator.
* 95% prediction intervals from the final model, exponentiated, with
  empirical coverage measured out of sample.
* The three Autotrader cars from the 2025 write-up, re-scored. They are
  Canadian listings with no US state, so they are priced for an 'average
  US state': predict at the reference state, then add the training-share-
  weighted mean of the state effects.
"""

import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from spec import F_M1, F_M2, F_M3, F_M4, SEED, load, split, split_legacy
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


def avg_state_adjustment(res, train):
    """Training-share-weighted mean of the state effects: the adjustment
    that turns a reference-state prediction into an 'average US state'
    prediction (in log units)."""
    shares = train["state"].value_counts(normalize=True)
    adj = 0.0
    for term, beta in res.params.items():
        if term.startswith("C(state"):
            level = term.split("[T.")[1].rstrip("]")
            adj += float(shares.get(level, 0.0)) * float(beta)
    return float(adj)


def log_r2(res, frame):
    pred = res.predict(frame)
    y = frame["log_price"].to_numpy()
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def main():
    df = load()
    train, test = split(df)
    cc_train, cc_test = split_legacy(train, test)

    legacy = {
        "M1 dollar (2025 spec)": (smf.ols(F_M1, data=cc_train).fit(), False, F_M1),
        "M2 log(price) + drive": (smf.ols(F_M2, data=cc_train).fit(), True, F_M2),
        "M3 final (+ age^2)": (smf.ols(F_M3, data=cc_train).fit(), True, F_M3),
    }
    m4 = smf.ols(F_M4, data=train).fit()
    smear = float(np.mean(np.exp(m4.resid)))
    m3 = legacy["M3 final (+ age^2)"][0]

    # ---- held-out test metrics, dollar space ----
    test_metrics = {}
    for name, (res, is_log, _) in legacy.items():
        pred = predict_dollars(res, cc_test, is_log)
        test_metrics[name] = dollar_metrics(cc_test["price"].to_numpy(),
                                            np.asarray(pred))
    test_metrics["M4 (same held-out listings as M3)"] = dollar_metrics(
        cc_test["price"].to_numpy(),
        np.asarray(predict_dollars(m4, cc_test, True)))
    test_metrics["M4 (full expanded test set)"] = dollar_metrics(
        test["price"].to_numpy(),
        np.asarray(predict_dollars(m4, test, True)))

    # ---- 5-fold CV: M1-M3 on the legacy training split, M4 expanded ----
    cv = {}
    fold_cc = np.random.default_rng(SEED).integers(0, 5, len(cc_train))
    for name, (_, is_log, formula) in legacy.items():
        folds = []
        for k in range(5):
            tr, va = cc_train[fold_cc != k], cc_train[fold_cc == k]
            res = smf.ols(formula, data=tr).fit()
            folds.append(dollar_metrics(
                va["price"].to_numpy(),
                np.asarray(predict_dollars(res, va, is_log))))
        cv[name] = {m: float(np.mean([f[m] for f in folds]))
                    for m in ["rmse", "mae", "mape", "r2"]}
    fold_x = np.random.default_rng(SEED).integers(0, 5, len(train))
    folds = []
    for k in range(5):
        tr, va = train[fold_x != k], train[fold_x == k]
        res = smf.ols(F_M4, data=tr).fit()
        folds.append(dollar_metrics(
            va["price"].to_numpy(),
            np.asarray(predict_dollars(res, va, True))))
    cv["M4 expanded data + state"] = {
        m: float(np.mean([f[m] for f in folds]))
        for m in ["rmse", "mae", "mape", "r2"]}

    # ---- held-out R^2 on the log scale ----
    log_r2_tests = {
        "M3 on legacy test": log_r2(m3, cc_test),
        "M4 on legacy test": log_r2(m4, cc_test),
        "M4 on expanded test": log_r2(m4, test),
    }

    # ---- 95% prediction intervals from the final model ----
    sf = m4.get_prediction(test).summary_frame(alpha=0.05)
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
    # Canadian listings, so no US state: priced for the 'average US state'.
    state_adj = avg_state_adjustment(m4, train)
    cars = pd.DataFrame([
        {"label": "2015 Toyota Corolla", "actual": 10048, "age": 10,
         "odometer": 81822, "cylinders_cat": "4", "manufacturer": "toyota",
         "condition": "good", "fuel": "gas", "title_status": "clean",
         "transmission": "automatic", "type": "sedan", "drive": "fwd",
         "state": "ca", "old_pred": 11236},
        {"label": "2022 Toyota RAV4", "actual": 20944, "age": 3,
         "odometer": 55910, "cylinders_cat": "4", "manufacturer": "toyota",
         "condition": "good", "fuel": "gas", "title_status": "clean",
         "transmission": "automatic", "type": "SUV", "drive": "4wd",
         "state": "ca", "old_pred": 23754},
        {"label": "2009 Lexus IS F", "actual": 29332, "age": 16,
         "odometer": 50952, "cylinders_cat": "8", "manufacturer": "lexus",
         "condition": "good", "fuel": "gas", "title_status": "clean",
         "transmission": "automatic", "type": "sedan", "drive": "rwd",
         "state": "ca", "old_pred": 20299},
    ])
    cars["odo10k"] = cars["odometer"] / 10_000
    # the 2025 model's error, recomputed from its published predictions
    cars["old_err_pct"] = (cars["old_pred"] - cars["actual"]).abs() / cars["actual"] * 100
    csf = m4.get_prediction(cars).summary_frame(alpha=0.05)
    # reference-state prediction + average-state adjustment, in log space
    cars["pred"] = np.exp(csf["mean"].to_numpy() + state_adj) * smear
    cars["pi_lo"] = np.exp(csf["obs_ci_lower"].to_numpy() + state_adj)
    cars["pi_hi"] = np.exp(csf["obs_ci_upper"].to_numpy() + state_adj)
    cars["err_pct"] = (cars["pred"] - cars["actual"]).abs() / cars["actual"] * 100
    cars["in_pi"] = cars["actual"].between(cars["pi_lo"], cars["pi_hi"])
    cars_out = cars.drop(columns=["odo10k"]).to_dict(orient="records")

    # ---- the same three archetypes, scored out of sample on 2021 data ----
    # The Corolla and RAV4 come from the held-out test split (selected by
    # content, with their real states). The dataset's only Lexus IS F sits
    # on the training side, so it is scored by refitting the model without
    # it -- a leave-one-out prediction, out of sample by construction.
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

    m4_loo = smf.ols(F_M4, data=train.drop(index=isf.index)).fit()
    smear_loo = float(np.mean(np.exp(m4_loo.resid)))

    for is_loo, res, sm in [(False, m4, smear), (True, m4_loo, smear_loo)]:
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

    # ---- depreciation curve: typical toyota sedan, average US state ----
    base = {"odo10k": None, "cylinders_cat": "4", "manufacturer": "toyota",
            "condition": "good", "fuel": "gas", "title_status": "clean",
            "transmission": "automatic", "type": "sedan", "drive": "fwd",
            "state": "ca"}
    ages = np.arange(0, 26)
    med_odo_by_age = train.groupby("age")["odo10k"].median()
    curve = pd.DataFrame([{**base, "age": a,
                           "odo10k": float(med_odo_by_age.get(a, np.nan))}
                          for a in ages]).dropna(subset=["odo10k"])
    psf = m4.get_prediction(curve).summary_frame(alpha=0.05)
    curve["pred"] = np.exp(psf["mean"] + state_adj) * smear
    curve["lo"] = np.exp(psf["mean_ci_lower"] + state_adj) * smear
    curve["hi"] = np.exp(psf["mean_ci_upper"] + state_adj) * smear

    with open(RESULTS / "validation.json", "w") as f:
        json.dump({"test_metrics": test_metrics, "cv": cv,
                   "log_r2": log_r2_tests,
                   "prediction_intervals": pi, "smearing_factor": smear,
                   "avg_state_adjustment": state_adj,
                   "example_cars": cars_out, "held_out_cars": held_out},
                  f, indent=2, default=str)
    curve.to_csv(RESULTS / "depreciation_curve.csv", index=False)

    print(json.dumps(test_metrics, indent=2))
    print("CV:", json.dumps(cv, indent=2))
    print("log R2:", json.dumps(log_r2_tests, indent=2))
    print("PI:", json.dumps(pi, indent=2))
    print("avg state adj:", round(state_adj, 4))
    print(cars[["label", "actual", "pred", "pi_lo", "pi_hi",
                "err_pct", "old_err_pct", "in_pi"]].round(0).to_string())
    print(held[["label", "price", "pred", "pi_lo", "pi_hi",
                "err_pct", "in_pi"]].round(0).to_string())


if __name__ == "__main__":
    main()
