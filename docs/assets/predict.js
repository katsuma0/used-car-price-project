/* The interactive predictor UI. Fetches data/predictor.json, builds the
 * form, and prices the car with CarPricer (assets/pricer.js) on every
 * change. All math runs in the page; there is no server. */
(function () {
    "use strict";

    var LABELS = {
        manufacturer: "brand",
        type: "body type",
        cylinders_cat: "cylinders",
        fuel: "fuel",
        condition: "condition",
        title_status: "title",
        transmission: "transmission",
        drive: "drive wheels",
        state: "state",
    };
    var LEVEL_LABELS = {
        cylinders_cat: function (lv) {
            return lv === "not stated" ? "not sure" : lv + " cylinders";
        },
        drive: function (lv) {
            return {"4wd": "four-wheel / all-wheel", "fwd": "front-wheel",
                    "rwd": "rear-wheel", "not stated": "not sure"}[lv] || lv;
        },
        condition: function (lv) {
            return lv === "not stated" ? "not sure" : lv;
        },
        title_status: function (lv) { return lv + " title"; },
    };
    var DEFAULTS = {
        manufacturer: "toyota", type: "sedan", cylinders_cat: "4",
        fuel: "gas", condition: "good", title_status: "clean",
        transmission: "automatic", drive: "not stated",
    };

    var fmt = function (v) {
        return "$" + Math.round(v).toLocaleString("en-US");
    };

    function el(tag, attrs, parent) {
        var e = document.createElement(tag);
        for (var k in attrs) {
            if (k === "text") e.textContent = attrs[k];
            else e.setAttribute(k, attrs[k]);
        }
        if (parent) parent.appendChild(e);
        return e;
    }

    function field(form, id, labelText) {
        var wrap = el("div", { "class": "p-field" }, form);
        el("label", { "for": "p-" + id, text: labelText }, wrap);
        return wrap;
    }

    function build(root, bundle) {
        root.textContent = "";
        var form = el("div", { "class": "p-grid" }, root);

        // model year + odometer
        var wrap = field(form, "year", "model year");
        var yearSel = el("select", { id: "p-year" }, wrap);
        for (var y = 2022; y >= 1996; y--) {
            el("option", { value: String(y), text: String(y) }, yearSel);
        }
        yearSel.value = "2015";

        wrap = field(form, "odo", "odometer (miles)");
        var odo = el("input", {
            id: "p-odo", type: "number", min: "100", max: "400000",
            step: "1000", value: "90000", inputmode: "numeric",
        }, wrap);

        var selects = {};
        Object.keys(LABELS).forEach(function (v) {
            var w = field(form, v, LABELS[v]);
            var sel = el("select", { id: "p-" + v }, w);
            if (v === "state") {
                el("option", { value: "__avg__", text: "anywhere in the us" }, sel);
                bundle.level_order.state.forEach(function (lv) {
                    el("option", { value: lv,
                                   text: bundle.state_names[lv] || lv }, sel);
                });
                sel.value = "__avg__";
            } else {
                var lab = LEVEL_LABELS[v] || function (x) { return x; };
                bundle.level_order[v].forEach(function (lv) {
                    el("option", { value: lv, text: lab(lv) }, sel);
                });
                sel.value = DEFAULTS[v];
            }
            selects[v] = sel;
        });

        var result = el("div", { "class": "p-result" }, root);
        var hero = el("div", { "class": "p-price", "aria-live": "polite" }, result);
        var range = el("div", { "class": "p-range" }, result);
        var note = el("div", { "class": "p-note" }, result);

        function update() {
            var odoVal = Math.min(400000, Math.max(100, Number(odo.value) || 0));
            var inputs = {
                age: Math.max(0, bundle.meta.posting_year - Number(yearSel.value)),
                odo10k: odoVal / 10000,
            };
            Object.keys(selects).forEach(function (v) {
                inputs[v] = selects[v].value;
            });
            var out = window.CarPricer.price(bundle, inputs);
            hero.textContent = fmt(out.price);
            range.textContent = "likely between " + fmt(out.lo) + " and "
                + fmt(out.hi) + " (95% range)";
            var msgs = ["asking prices in the spring-2021 market, from "
                        + bundle.meta.trained_on + "."];
            if (Number(odo.value) > 400000 || (Number(odo.value) || 0) < 100) {
                msgs.push("odometer clamped to the 100–400,000 mile range "
                          + "the model trained on.");
            }
            if (out.price > bundle.meta.price_window[1]
                    || out.price < bundle.meta.price_window[0]) {
                msgs.push("this one lands outside the $1,000–$125,000 "
                          + "window of the training listings, so take the "
                          + "number with extra salt.");
            }
            note.textContent = msgs.join(" ");
        }

        root.addEventListener("change", update);
        odo.addEventListener("input", update);
        update();
    }

    function init() {
        var root = document.getElementById("predictor");
        if (!root) return;
        fetch("data/predictor.json")
            .then(function (r) {
                if (!r.ok) throw new Error("HTTP " + r.status);
                return r.json();
            })
            .then(function (bundle) { build(root, bundle); })
            .catch(function (err) {
                root.textContent = "the predictor could not load ("
                    + err.message + ") — the write-up below works fine "
                    + "without it.";
            });
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", init);
    } else {
        init();
    }
}());
