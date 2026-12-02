"""Fit the models and run the inference the report quotes.

Everything here is fit on the 80% training split only; the held-out 20%
is touched by validate.py alone. Outputs land in results/ as JSON/CSV.
"""

import json
import shutil

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

from spec import F_M1, F_M2, F_M3, F_M3_NOMFR, F_M4, load, split, split_legacy
from style import RESULTS


def boxcox_profile(train):
    """Profile log-likelihood of the Box-Cox transform of price within the
    full covariate model (the transformation is chosen for the *model*, not
    the marginal distribution)."""
    y = train["price"].to_numpy()
    X = smf.ols(F_M4, data=train).exog  # design matrix of the final spec
    n = len(y)
    logy = np.log(y)

    def loglik(lam):
        if abs(lam) < 1e-9:
            z = logy
        else:
            z = (y ** lam - 1.0) / lam
        resid = z - X @ np.linalg.lstsq(X, z, rcond=None)[0]
        sigma2 = resid @ resid / n
        return -n / 2 * np.log(sigma2) + (lam - 1) * logy.sum()

    lams = np.linspace(-0.3, 0.5, 161)
    lls = np.array([loglik(l) for l in lams])
    mle = lams[lls.argmax()]
    # 95% profile-likelihood interval: within chi2(1)/2 of the max
    cut = lls.max() - stats.chi2.ppf(0.95, 1) / 2
    inside = lams[lls >= cut]
    return {"lambdas": lams.tolist(), "loglik": lls.tolist(),
            "mle": float(mle), "ci": [float(inside.min()), float(inside.max())],
            "cut": float(cut)}


def model_summary(res, name, formula):
    return {
        "name": name,
        "formula": formula,
        "nobs": int(res.nobs),
        "df_model": int(res.df_model),
        "r2": float(res.rsquared),
        "adj_r2": float(res.rsquared_adj),
        "aic": float(res.aic),
        "bic": float(res.bic),
        "f_stat": float(res.fvalue),
        "f_p": float(res.f_pvalue),
        "resid_se": float(np.sqrt(res.mse_resid)),
    }


def vif_table(train):
    """VIFs for the final specification without its polynomial term (a
    polynomial is collinear with its base by construction)."""
    formula = F_M4.replace(" + I(age**2)", "")
    mod = smf.ols(formula, data=train)
    X = mod.exog
    names = mod.exog_names
    out = []
    # group dummy columns back to their variable for readability
    for i, nm in enumerate(names):
        if nm == "Intercept":
            continue
        out.append({"term": nm, "vif": float(variance_inflation_factor(X, i))})
    return pd.DataFrame(out)


def main():
    df = load()
    train, test = split(df)
    cc_train, cc_test = split_legacy(train, test)
    print(f"train {len(train):,} / test {len(test):,} "
          f"(legacy {len(cc_train):,} / {len(cc_test):,})")

    # ---- fits: M1-M3 on the strict complete-case subset, M4 on all ----
    m1 = smf.ols(F_M1, data=cc_train).fit()
    m2 = smf.ols(F_M2, data=cc_train).fit()
    m3 = smf.ols(F_M3, data=cc_train).fit()
    m3_nomfr = smf.ols(F_M3_NOMFR, data=cc_train).fit()
    m4 = smf.ols(F_M4, data=train).fit()

    summaries = [model_summary(m1, "M1 dollar (2025 spec)", F_M1),
                 model_summary(m2, "M2 log(price) + drive", F_M2),
                 model_summary(m3, "M3 final (+ age^2)", F_M3),
                 model_summary(m4, "M4 expanded data + state", F_M4)]

    # ---- nested tests: classical partial F, plus the HC1-robust Wald
    # version (Breusch-Pagan rejects homoskedasticity, so the robust Wald
    # is the test the report quotes) ----
    def partial_f(small, big, label):
        f, p, dfd = big.compare_f_test(small)
        return {"test": label, "F": float(f), "p": float(p),
                "df_num": int(dfd), "df_den": int(big.df_resid)}

    def robust_wald(res, terms, label):
        rob = res.get_robustcov_results(cov_type="HC1")
        names = res.model.exog_names
        idx = [i for i, nm in enumerate(names) if nm in terms]
        R = np.zeros((len(idx), len(names)))
        for r, i in enumerate(idx):
            R[r, i] = 1.0
        w = rob.wald_test(R, use_f=True, scalar=True)
        return {"test": label, "F": float(w.statistic), "p": float(w.pvalue),
                "df_num": len(idx), "df_den": int(res.df_resid)}

    mfr_terms = [nm for nm in m3.model.exog_names if nm.startswith("C(manufacturer")]
    state_terms = [nm for nm in m4.model.exog_names if nm.startswith("C(state")]
    ftests = [
        partial_f(m2, m3, "curvature: add age^2 to M2 (classical)"),
        partial_f(m3_nomfr, m3, "brand: manufacturer block in M3 (classical)"),
        robust_wald(m3, ["I(age ** 2)"], "curvature: age^2 in M3 (HC1 robust Wald)"),
        robust_wald(m3, mfr_terms, "brand: manufacturer block in M3 (HC1 robust Wald)"),
        robust_wald(m4, state_terms, "region: state block in M4 (HC1 robust Wald)"),
    ]

    # ---- Breusch-Pagan ----
    bp = {}
    for nm, res in [("M1_dollar", m1), ("M3_log", m3), ("M4_log", m4)]:
        lm, lmp, fst, fp = het_breuschpagan(res.resid, res.model.exog)
        bp[nm] = {"lm": float(lm), "lm_p": float(lmp)}

    # ---- final (M4) coefficient table with robust (HC1) inference ----
    rob = m4.get_robustcov_results(cov_type="HC1")
    names = m4.model.exog_names
    ci = rob.conf_int()
    coefs = pd.DataFrame({
        "term": names,
        "beta": rob.params,
        "se_hc1": rob.bse,
        "t": rob.tvalues,
        "p": rob.pvalues,
        "ci_lo": ci[:, 0],
        "ci_hi": ci[:, 1],
    })
    # percent effect on price for the log model
    for c in ["beta", "ci_lo", "ci_hi"]:
        coefs[f"pct_{c}"] = (np.exp(coefs[c]) - 1) * 100
    coefs.to_csv(RESULTS / "coefs_final.csv", index=False)

    # classical (non-robust) table too, for the appendix
    cic = m4.conf_int()
    pd.DataFrame({
        "term": names, "beta": m4.params.to_numpy(),
        "se": m4.bse.to_numpy(), "t": m4.tvalues.to_numpy(),
        "p": m4.pvalues.to_numpy(),
        "ci_lo": cic[0].to_numpy(), "ci_hi": cic[1].to_numpy(),
    }).to_csv(RESULTS / "coefs_final_classical.csv", index=False)

    vif = vif_table(train)
    vif.to_csv(RESULTS / "vif.csv", index=False)

    # keep the copies the report links in sync with results/
    site_data = RESULTS.parent / "docs" / "data"
    site_data.mkdir(parents=True, exist_ok=True)
    for fn in ["coefs_final.csv", "vif.csv"]:
        shutil.copy(RESULTS / fn, site_data / fn)

    bc = boxcox_profile(train)

    with open(RESULTS / "models.json", "w") as f:
        json.dump({"models": summaries, "f_tests": ftests,
                   "breusch_pagan": bp,
                   "boxcox": {k: bc[k] for k in ["mle", "ci"]},
                   "train_n": len(train), "test_n": len(test)}, f, indent=2)
    with open(RESULTS / "boxcox_profile.json", "w") as f:
        json.dump(bc, f)

    # ---- residual/diagnostic arrays for figures (sampled for plotting) ----
    infl = m4.get_influence()
    diag = pd.DataFrame({
        "fitted": m4.fittedvalues,
        "resid": m4.resid,
        "student": infl.resid_studentized_internal,
        "leverage": infl.hat_matrix_diag,
        "cooks": infl.cooks_distance[0],
    })
    diag.to_parquet(RESULTS / "diag_m4.parquet")
    pd.DataFrame({"fitted": m1.fittedvalues, "resid": m1.resid}).to_parquet(
        RESULTS / "diag_m1.parquet")

    print(json.dumps(summaries, indent=2))
    print("F-tests:", json.dumps(ftests, indent=2))
    print("BP:", json.dumps(bp, indent=2))
    print("Box-Cox lambda MLE:", bc["mle"], "CI:", bc["ci"])
    print("VIF max:", vif.vif.max(), "| >5:", vif[vif.vif > 5].to_string())
    print("worst Cook's D:", float(diag.cooks.max()))


if __name__ == "__main__":
    main()
