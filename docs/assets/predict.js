/* The interactive predictor UI: tap-to-choose buttons for every category,
 * sliders for model year and kilometres, price shown in Canadian dollars.
 * Fetches data/predictor.json and prices the car with CarPricer
 * (assets/pricer.js) on every change. All math runs in the page.
 *
 * Unit handling: the model was fit on US listings in miles and US dollars.
 * Kilometres are converted to miles before pricing, and the result is
 * converted to CAD at the spring-2021 exchange rate (the same months the
 * listings were posted), so the number stays a 2021 asking price. The
 * model has US state effects; the page always prices at the
 * training-weighted average state. */
(function () {
    "use strict";

    var KM_PER_MILE = 1.609344;
    var USD_TO_CAD = 1.23;          // bank of canada avg, apr-may 2021
    var KM_MIN = 0, KM_MAX = 640000; // model trained on 100-400,000 miles
    var BRANDS_SHOWN = 12;

    var GROUPS = [
        { v: "manufacturer", label: "brand" },
        { v: "type", label: "body type",
          order: ["sedan", "SUV", "hatchback", "coupe", "wagon", "convertible",
                  "mini-van", "van", "pickup", "truck", "offroad"],
          text: { "SUV": "suv", "mini-van": "minivan", "offroad": "off-roader" } },
        { v: "fuel", label: "fuel",
          order: ["gas", "hybrid", "electric", "diesel"] },
        { v: "transmission", label: "transmission",
          order: ["automatic", "manual"] },
        { v: "drive", label: "drive wheels",
          order: ["fwd", "rwd", "4wd", "not stated"],
          text: { "fwd": "front", "rwd": "rear", "4wd": "4x4 / awd",
                  "not stated": "not sure" } },
        { v: "cylinders_cat", label: "cylinders",
          order: ["3", "4", "5", "6", "8", "10 or more", "not stated"],
          text: { "10 or more": "10+", "not stated": "not sure" },
          hint: "electric car? pick “not sure”." },
        { v: "condition", label: "condition",
          order: ["new", "like new", "excellent", "good", "fair", "salvage",
                  "not stated"],
          text: { "not stated": "not sure" } },
        { v: "title_status", label: "title history",
          order: ["clean", "rebuilt", "salvage"] },
    ];
    var DEFAULTS = {
        manufacturer: "toyota", type: "sedan", fuel: "gas",
        transmission: "automatic", drive: "fwd", cylinders_cat: "4",
        condition: "good", title_status: "clean",
    };

    // usd -> cad, rounded to the nearest $50 (the model isn't more precise)
    function cad(v) {
        return "$" + (Math.round(v * USD_TO_CAD / 50) * 50).toLocaleString("en-CA");
    }
    function kmText(n) { return n.toLocaleString("en-CA") + " km"; }

    function el(tag, attrs, parent) {
        var e = document.createElement(tag);
        for (var k in attrs) {
            if (k === "text") e.textContent = attrs[k];
            else e.setAttribute(k, attrs[k]);
        }
        if (parent) parent.appendChild(e);
        return e;
    }

    // one row of tap-to-choose buttons: native radios, so keyboard and
    // screen readers work without any extra code
    function chipGroup(form, g, levels, state) {
        var fs = el("fieldset", { "class": "p-group" }, form);
        el("legend", { text: g.label }, fs);
        var row = el("div", { "class": "p-chips" }, fs);
        levels.forEach(function (lv, i) {
            var id = "p-" + g.v + "-" + i;
            var input = el("input", { type: "radio", name: g.v, id: id,
                                      value: lv }, row);
            if (lv === state[g.v]) input.checked = true;
            var lab = el("label", { "for": id,
                                    text: (g.text && g.text[lv]) || lv }, row);
            if (g.v === "manufacturer" && i >= BRANDS_SHOWN) {
                input.classList.add("p-extra");
                lab.classList.add("p-extra");
            }
        });
        if (g.v === "manufacturer" && levels.length > BRANDS_SHOWN) {
            var more = el("button", { type: "button", "class": "p-more",
                                      "aria-expanded": "false",
                text: "+ " + (levels.length - BRANDS_SHOWN) + " more brands" }, fs);
            more.addEventListener("click", function () {
                var open = fs.classList.toggle("p-open");
                more.setAttribute("aria-expanded", String(open));
                more.textContent = open ? "fewer brands"
                    : "+ " + (levels.length - BRANDS_SHOWN) + " more brands";
            });
        }
        if (g.hint) el("p", { "class": "p-hint", text: g.hint }, fs);
    }

    function slider(form, id, label, min, max, step, value, fmt) {
        var fs = el("div", { "class": "p-group p-slider" }, form);
        var head = el("div", { "class": "p-slider-head" }, fs);
        el("label", { "for": id, text: label }, head);
        var out = el("output", { "for": id, "class": "p-slider-val" }, head);
        var input = el("input", { type: "range", id: id, min: String(min),
                                  max: String(max), step: String(step),
                                  value: String(value) }, fs);
        var show = function () { out.textContent = fmt(Number(input.value)); };
        input.addEventListener("input", show);
        show();
        return input;
    }

    function build(root, bundle) {
        root.textContent = "";

        // the answer sits on top and stays in view while choosing
        var result = el("div", { "class": "p-result", "aria-live": "polite" }, root);
        el("div", { "class": "p-result-label", text: "estimated asking price" }, result);
        var hero = el("div", { "class": "p-price" }, result);
        var range = el("div", { "class": "p-range" }, result);

        var form = el("form", { "class": "p-form" }, root);
        form.addEventListener("submit", function (e) { e.preventDefault(); });

        var year = slider(form, "p-year", "model year", 1996, 2022, 1, 2015,
                          String);
        var km = slider(form, "p-km", "odometer", KM_MIN, KM_MAX, 5000, 145000,
                        kmText);

        var state = {};
        GROUPS.forEach(function (g) {
            var available = bundle.level_order[g.v];
            var levels = g.order
                ? g.order.filter(function (lv) { return available.indexOf(lv) >= 0; })
                : available.slice();
            state[g.v] = DEFAULTS[g.v];
            chipGroup(form, g, levels, state);
        });

        var note = el("p", { "class": "p-note" }, root);
        note.textContent = "prices in canadian dollars. the model learned from "
            + bundle.meta.trained_on + ", so this is what a us seller asked "
            + "in 2021, converted at that spring's exchange rate (1 usd = "
            + USD_TO_CAD + " cad). canadian dealers usually ask more.";

        function update() {
            GROUPS.forEach(function (g) {
                var c = form.querySelector('input[name="' + g.v + '"]:checked');
                if (c) state[g.v] = c.value;
            });
            // keep a chosen hidden brand visible
            var picked = form.querySelector('input[name="manufacturer"]:checked');
            if (picked && picked.classList.contains("p-extra")) {
                var fs = picked.closest("fieldset");
                if (!fs.classList.contains("p-open")) {
                    fs.querySelector(".p-more").click();
                }
            }
            var miles = Math.max(100, Number(km.value) / KM_PER_MILE);
            var inputs = {
                age: Math.max(0, bundle.meta.posting_year - Number(year.value)),
                odo10k: Math.min(400000, miles) / 10000,
                state: "__avg__",
            };
            for (var k in state) inputs[k] = state[k];
            var out = window.CarPricer.price(bundle, inputs);
            hero.textContent = cad(out.price);
            range.textContent = "likely between " + cad(out.lo) + " and "
                + cad(out.hi);
        }

        form.addEventListener("change", update);
        form.addEventListener("input", update);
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
                root.textContent = "the price calculator could not load ("
                    + err.message + ").";
            });
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", init);
    } else {
        init();
    }
}());
