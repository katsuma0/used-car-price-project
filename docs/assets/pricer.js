/* The pricing math for the car price predictor.
 *
 * The model is a linear regression on log(price), so a prediction is:
 *   log(price) = intercept + b_age*age + b_age2*age^2 + b_odo*odo10k
 *                + one coefficient per chosen category level
 * then exp(), times Duan's smearing factor. The 95% range is
 * exp(log mean +/- 1.96 * residual SE) -- with ~102k training rows the
 * leverage part of the prediction variance is typically below 0.2% (about
 * 1% for the rarest feature combinations) and is ignored.
 *
 * Works as a browser script (defines window.CarPricer) and as a CommonJS
 * module, so scripts/test_predictor.mjs can prove this file reproduces
 * the statsmodels predictions exactly.
 */
(function (root, factory) {
    if (typeof module === "object" && module.exports) {
        module.exports = factory();
    } else {
        root.CarPricer = factory();
    }
}(typeof self !== "undefined" ? self : this, function () {
    "use strict";

    var Z95 = 1.959964;

    /* inputs: { age, odo10k, manufacturer, type, cylinders_cat, fuel,
     *           condition, title_status, transmission, drive, state }
     * state may be "__avg__" for "anywhere in the us". */
    function price(bundle, inputs) {
        var lm = bundle.intercept
            + bundle.numeric.age * inputs.age
            + bundle.numeric.age2 * inputs.age * inputs.age
            + bundle.numeric.odo10k * inputs.odo10k;
        var vars = ["manufacturer", "type", "cylinders_cat", "fuel",
                    "condition", "title_status", "transmission", "drive"];
        for (var i = 0; i < vars.length; i++) {
            var v = vars[i];
            var beta = bundle.categories[v][inputs[v]];
            if (typeof beta !== "number") {
                throw new Error("unknown level '" + inputs[v] + "' for " + v);
            }
            lm += beta;
        }
        if (inputs.state === "__avg__") {
            lm += bundle.avg_state_adjustment;
        } else {
            var sb = bundle.categories.state[inputs.state];
            if (typeof sb !== "number") {
                throw new Error("unknown state '" + inputs.state + "'");
            }
            lm += sb;
        }
        return {
            logMean: lm,
            price: Math.exp(lm) * bundle.smear,
            lo: Math.exp(lm - Z95 * bundle.resid_se),
            hi: Math.exp(lm + Z95 * bundle.resid_se),
        };
    }

    return { price: price, Z95: Z95 };
}));
