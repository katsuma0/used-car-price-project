/* The interactive predictor: tap-to-choose buttons, sliders, and a live
 * "watch the regression work" panel.
 *
 * The model is linear in log(price):
 *   log(price) = b0 + b_age*age + b_age2*age^2 + b_odo*odo + one weight
 *                per chosen category (+ the average state effect)
 * so the panel can show exactly what the model does: every choice adds its
 * weight to a running total (the contribution bars), and the total is
 * turned back into dollars. Because the sum happens in log space, the
 * effects multiply in dollars -- that's why each bar is labelled with a
 * percentage.
 *
 * The chart below the bars draws the model as a line through a sample of
 * real listings. Each dot is a listing's partial residual: its own log
 * price with every term except the plotted one (kilometres or age)
 * swapped for the visitor's car. That makes the dots scatter around the
 * line exactly the way the regression sees them.
 *
 * Units: the model was fit on US listings in miles and US dollars.
 * Kilometres are converted to miles, and prices are shown in CAD at the
 * spring-2021 exchange rate (the months the listings were posted). The
 * page always prices at the training-weighted average US state. */
(function () {
    "use strict";

    var KM_PER_MILE = 1.609344;
    var USD_TO_CAD = 1.23;            // bank of canada avg, apr-may 2021
    var KM_MAX = 640000;              // model trained on 100-400,000 miles
    var BRANDS_SHOWN = 12;
    var BAR_SCALE = 1.6;              // log units at the end of a bar track
    var REDUCED = window.matchMedia
        && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    var GROUPS = [
        { v: "manufacturer", label: "brand", row: "brand" },
        { v: "type", label: "body type", row: "body type",
          order: ["sedan", "SUV", "hatchback", "coupe", "wagon", "convertible",
                  "mini-van", "van", "pickup", "truck", "offroad"],
          text: { "SUV": "suv", "mini-van": "minivan", "offroad": "off-roader" } },
        { v: "fuel", label: "fuel", row: "fuel",
          order: ["gas", "hybrid", "electric", "diesel"] },
        { v: "transmission", label: "transmission", row: "transmission",
          order: ["automatic", "manual"] },
        { v: "drive", label: "drive wheels", row: "drive",
          order: ["fwd", "rwd", "4wd", "not stated"],
          text: { "fwd": "front", "rwd": "rear", "4wd": "4x4 / awd",
                  "not stated": "not sure" } },
        { v: "cylinders_cat", label: "cylinders", row: "cylinders",
          order: ["3", "4", "5", "6", "8", "10 or more", "not stated"],
          text: { "10 or more": "10+", "not stated": "not sure" },
          hint: "electric car? pick “not sure”." },
        { v: "condition", label: "condition", row: "condition",
          order: ["new", "like new", "excellent", "good", "fair", "salvage",
                  "not stated"],
          text: { "not stated": "not sure" } },
        { v: "title_status", label: "title history", row: "title",
          order: ["clean", "rebuilt", "salvage"] },
    ];
    var CAT_VARS = GROUPS.map(function (g) { return g.v; });
    var DEFAULTS = {
        manufacturer: "toyota", type: "sedan", fuel: "gas",
        transmission: "automatic", drive: "fwd", cylinders_cat: "4",
        condition: "good", title_status: "clean",
    };
    // the model's reference car: every weight is measured against it
    var BASELINE = {
        manufacturer: "ford", type: "sedan", fuel: "gas",
        transmission: "automatic", drive: "fwd", cylinders_cat: "4",
        condition: "good", title_status: "clean",
    };

    // ------------------------------------------------------------ helpers
    function el(tag, attrs, parent) {
        var e = document.createElement(tag);
        for (var k in attrs) {
            if (k === "text") e.textContent = attrs[k];
            else e.setAttribute(k, attrs[k]);
        }
        if (parent) parent.appendChild(e);
        return e;
    }
    var SVGNS = "http://www.w3.org/2000/svg";
    function sv(tag, attrs, parent) {
        var e = document.createElementNS(SVGNS, tag);
        for (var k in attrs) {
            if (k === "text") e.textContent = attrs[k];
            else e.setAttribute(k, attrs[k]);
        }
        if (parent) parent.appendChild(e);
        return e;
    }
    function round50(cadValue) { return Math.round(cadValue / 50) * 50; }
    function money(cadValue) {
        return "$" + round50(cadValue).toLocaleString("en-CA");
    }
    function usdToCad(usd) { return usd * USD_TO_CAD; }
    function kmText(n) { return n.toLocaleString("en-CA") + " km"; }
    function pct(logEffect) {
        var p = (Math.exp(logEffect) - 1) * 100;
        if (Math.abs(p) < 0.5) return "±0%";
        return (p > 0 ? "+" : "−") + Math.abs(p).toFixed(0) + "%";
    }
    function signed(x, digits) {
        var s = Math.abs(x).toFixed(digits);
        return (x < 0 ? "−" : "+") + s;
    }
    function easeOut(t) { return 1 - Math.pow(1 - t, 3); }

    // animate a number in an element from its last value to a new one
    function tweenNumber(node, to, fmt, ms) {
        var from = node._value === undefined ? to : node._value;
        node._value = to;
        if (node._raf) cancelAnimationFrame(node._raf);
        if (REDUCED || from === to) { node.textContent = fmt(to); return; }
        var t0 = null;
        function step(ts) {
            if (t0 === null) t0 = ts;
            var k = Math.min(1, (ts - t0) / ms);
            node.textContent = fmt(from + (to - from) * easeOut(k));
            if (k < 1) node._raf = requestAnimationFrame(step);
        }
        node._raf = requestAnimationFrame(step);
    }

    // ------------------------------------------------------- the controls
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

    // ---------------------------------------------- the contribution bars
    function buildBars(parent, names) {
        var wrap = el("div", { "class": "v-bars", role: "list" }, parent);
        var rows = {};
        function addRow(key, label) {
            var r = el("div", { "class": "v-row", role: "listitem",
                                "data-key": key }, wrap);
            var lab = el("div", { "class": "v-label" }, r);
            el("span", { "class": "v-name", text: label }, lab);
            var val = el("span", { "class": "v-val" }, lab);
            var track = el("div", { "class": "v-track", "aria-hidden": "true" }, r);
            var bar = el("div", { "class": "v-bar" }, track);
            var right = el("div", { "class": "v-eff" }, r);
            var eff = el("span", { "class": "v-pct" }, right);
            var w = el("span", { "class": "v-w" }, right);
            rows[key] = { row: r, val: val, bar: bar, eff: eff, w: w };
        }
        addRow("year", names.year);
        addRow("km", names.km);
        GROUPS.forEach(function (g) { addRow(g.v, g.row); });
        return rows;
    }

    function setBar(row, logEffect) {
        var c = Math.max(-BAR_SCALE, Math.min(BAR_SCALE, logEffect));
        var half = Math.abs(c) / BAR_SCALE * 50;
        row.bar.style.width = half + "%";
        row.bar.style.left = (c < 0 ? 50 - half : 50) + "%";
        row.bar.classList.toggle("is-neg", c < 0);
        row.bar.classList.toggle("is-zero", Math.abs(c) < 0.005);
        row.eff.textContent = pct(logEffect);
    }

    function flash(row) {
        if (!row || REDUCED) return;
        row.row.classList.remove("is-flash");
        void row.row.offsetWidth;   // restart the animation
        row.row.classList.add("is-flash");
    }

    // ----------------------------------------------- the regression chart
    var W = 560, H = 310, ML = 52, MR = 14, MT = 12, MB = 36;
    var Y_MIN = Math.log(1000), Y_MAX = Math.log(150000);  // in CAD
    var Y_TICKS = [3000, 10000, 30000, 100000];

    function yPix(logCad) {
        return MT + (Y_MAX - logCad) / (Y_MAX - Y_MIN) * (H - MT - MB);
    }
    var PX_PER_LOG = (H - MT - MB) / (Y_MAX - Y_MIN);

    function buildChart(parent, spec, bundle, sample) {
        var svg = sv("svg", { viewBox: "0 0 " + W + " " + H, "class": "v-chart",
                              role: "img", "aria-label": spec.aria }, parent);
        var clipId = "v-clip-" + spec.key;
        var defs = sv("defs", {}, svg);
        var cp = sv("clipPath", { id: clipId }, defs);
        sv("rect", { x: ML, y: MT, width: W - ML - MR, height: H - MT - MB }, cp);

        // gridlines + y ticks (CAD)
        Y_TICKS.forEach(function (v) {
            var y = yPix(Math.log(v));
            sv("line", { x1: ML, x2: W - MR, y1: y, y2: y, "class": "v-grid" }, svg);
            sv("text", { x: ML - 8, y: y + 4, "class": "v-tick", "text-anchor": "end",
                         text: "$" + (v >= 1000 ? (v / 1000) + "k" : v) }, svg);
        });
        // x ticks
        spec.xTicks.forEach(function (t) {
            var x = spec.xPix(t);
            sv("line", { x1: x, x2: x, y1: H - MB, y2: H - MB + 4, "class": "v-axis" }, svg);
            sv("text", { x: x, y: H - MB + 17, "class": "v-tick", "text-anchor": "middle",
                         text: spec.xFmt(t) }, svg);
        });
        sv("line", { x1: ML, x2: W - MR, y1: H - MB, y2: H - MB, "class": "v-axis" }, svg);
        sv("text", { x: (ML + W - MR) / 2, y: H - 3, "class": "v-axlabel",
                     "text-anchor": "middle", text: spec.xLabel }, svg);

        // everything that depends on the visitor's car sits in one layer:
        // changing a choice shifts every dot and the line by the same
        // amount, so the whole layer slides up or down
        var clip = sv("g", { "clip-path": "url(#" + clipId + ")" }, svg);
        var layer = sv("g", { "class": "v-layer" }, clip);
        var toCad = Math.log(bundle.smear * USD_TO_CAD);

        // dots: partial residuals at offset K = 0
        var n = sample.age.length;
        for (var i = 0; i < n; i++) {
            var r = spec.residual(i);
            var xv = spec.xOf(i);
            if (xv < spec.xMin || xv > spec.xMax) continue;
            sv("circle", { cx: spec.xPix(xv), cy: yPix(r + toCad), r: 2.6,
                           "class": "v-dot" }, layer);
        }
        // the model line at K = 0
        var d = "";
        for (var s = 0; s <= 80; s++) {
            var xv2 = spec.xMin + (spec.xMax - spec.xMin) * s / 80;
            d += (s ? "L" : "M") + spec.xPix(xv2).toFixed(1) + ","
                + yPix(spec.line(xv2) + toCad).toFixed(1);
        }
        sv("path", { d: d, "class": "v-line" }, layer);
        // the visitor's car
        var marker = sv("g", { "class": "v-marker" }, layer);
        sv("circle", { r: 7.5, "class": "v-marker-dot" }, marker);

        return {
            svg: svg, layer: layer, marker: marker,
            update: function (K, xNow) {
                var xc = Math.max(spec.xMin, Math.min(spec.xMax, xNow));
                layer.style.transform = "translateY(" + (-K * PX_PER_LOG).toFixed(2) + "px)";
                marker.style.transform = "translate(" + spec.xPix(xc).toFixed(2) + "px,"
                    + yPix(spec.line(xc) + toCad).toFixed(2) + "px)";
            },
        };
    }

    // ------------------------------------------------------------- build
    function build(root, bundle) {
        root.textContent = "";
        var cats = bundle.categories;
        var num = bundle.numeric;
        var sample = bundle.sample;
        var stateLevels = bundle.level_order.state;

        // layout. the side column holds the price and the weight bars; on
        // wide screens it stays pinned beside the controls, so every tap
        // shows its bar move. the sliders sit right above the regression
        // chart, so dragging one slides your car along the line. on phones
        // everything stacks and the price pins to the top.
        var side = el("div", { "class": "p-side" }, root);
        var result = el("div", { "class": "p-result" }, side);
        el("div", { "class": "p-result-label", text: "estimated asking price" }, result);
        var hero = el("div", { "class": "p-price", "aria-live": "polite" }, result);
        var range = el("div", { "class": "p-range" }, result);

        var form = el("form", { "class": "p-form" }, root);
        form.addEventListener("submit", function (e) { e.preventDefault(); });
        var sliderBox = el("div", { "class": "p-sliders" }, form);
        var chartBox = el("section", { "class": "p-chartbox",
                                       "aria-label": "the regression line" }, form);
        var chipBox = el("div", { "class": "p-chipbox" }, form);

        var viz = el("section", { "class": "p-viz", "aria-label": "how the model priced this car" }, side);
        el("h3", { "class": "v-title", text: "how the model got there" }, viz);
        el("p", { "class": "v-lede", text: "linear regression in one line: start "
            + "from a baseline car, then add a weight for every attribute. the "
            + "weights add up in log space, so each one multiplies the price "
            + "by a fixed percentage." }, viz);

        var baseRow = el("div", { "class": "v-base" }, viz);
        el("span", { "class": "v-name", text: "start: brand-new ford sedan, 0 km" }, baseRow);
        var baseVal = el("span", { "class": "v-base-val" }, baseRow);

        var rows = buildBars(viz, {
            year: "model year \u00b7 w " + signed(num.age, 3) + "/yr + age\u00b2",
            km: "kilometres \u00b7 w " + signed(num.odo10k / KM_PER_MILE, 4) + "/10k",
        });

        var sumRow = el("div", { "class": "v-sum" }, viz);
        el("span", { "class": "v-name", text: "= your car" }, sumRow);
        var sumVal = el("span", { "class": "v-sum-val" }, sumRow);

        var eq = el("p", { "class": "v-eq" }, viz);

        // the regression chart, two views
        el("h3", { "class": "v-title", text: "the regression line" }, chartBox);
        var tabs = el("div", { "class": "v-tabs", role: "tablist" }, chartBox);
        var chartWrap = el("div", { "class": "v-charts" }, chartBox);
        var legend = el("p", { "class": "v-legend" }, chartBox);

        // ---- contributions for any car
        function catSum(sel) {
            var s = 0;
            CAT_VARS.forEach(function (v) { s += cats[v][sel[v]]; });
            return s;
        }
        function ageTerm(age) { return num.age * age + num.age2 * age * age; }
        function odoTerm(odo10k) { return num.odo10k * odo10k; }
        // the sample's categorical columns are indexes into level_order
        function sampleCats(i) {
            var s = 0;
            CAT_VARS.forEach(function (v) {
                s += cats[v][bundle.level_order[v][sample[v][i]]];
            });
            return s + cats.state[stateLevels[sample.state[i]]];
        }
        var sampleCatCache = sample.age.map(function (_, i) { return sampleCats(i); });

        var b0 = bundle.intercept + bundle.avg_state_adjustment;
        var specs = [
            { key: "km", tab: "price vs kilometres",
              aria: "chart of asking price against kilometres: the model's line through real listings, with your car marked",
              xLabel: "odometer (km)", xMin: 0, xMax: 640000,
              xTicks: [0, 100000, 200000, 300000, 400000, 500000, 600000],
              xFmt: function (t) { return t === 0 ? "0" : (t / 1000) + "k"; },
              xPix: function (t) { return ML + t / 640000 * (W - ML - MR); },
              xOf: function (i) { return sample.odo10k[i] * 10000 * KM_PER_MILE; },
              residual: function (i) {
                  // remove everything except the intercept and km term
                  return sample.log_price[i] - ageTerm(sample.age[i])
                      - sampleCatCache[i] + bundle.avg_state_adjustment;
              },
              line: function (km) { return b0 + odoTerm(km / KM_PER_MILE / 10000); },
              offset: function (st) { return ageTerm(st.age) + catSum(st.sel); },
              x: function (st) { return st.km; },
              legend: "each dot is a real listing, adjusted to match your car on "
                  + "everything except kilometres. the line is the model; "
                  + "on this log scale it's perfectly straight: every 10,000 km "
                  + "takes the same share off the price." },
            { key: "year", tab: "price vs model year",
              aria: "chart of asking price against model year: the model's curve through real listings, with your car marked",
              xLabel: "model year", xMin: 1996, xMax: 2021,
              xTicks: [1996, 2000, 2005, 2010, 2015, 2020],
              xFmt: String,
              xPix: function (t) { return ML + (t - 1996) / (2021 - 1996) * (W - ML - MR); },
              xOf: function (i) {
                  // spread each year's column a little so the dots don't stack
                  var jit = ((i * 7919) % 100) / 100 - 0.5;
                  return bundle.meta.posting_year - sample.age[i] + jit * 0.6;
              },
              residual: function (i) {
                  return sample.log_price[i] - odoTerm(sample.odo10k[i])
                      - sampleCatCache[i] + bundle.avg_state_adjustment;
              },
              line: function (yr) { return b0 + ageTerm(bundle.meta.posting_year - yr); },
              offset: function (st) { return odoTerm(st.odo10k) + catSum(st.sel); },
              x: function (st) { return bundle.meta.posting_year - st.age; },
              legend: "each dot is a real listing, adjusted to match your car on "
                  + "everything except its age. the curve is the model: cars "
                  + "lose value fast when new, then the drop flattens (the "
                  + "age² term)." },
        ];
        var charts = [], tabButtons = [];
        var active = 0;
        specs.forEach(function (spec, k) {
            var b = el("button", { type: "button", role: "tab", "class": "v-tab",
                                   "aria-selected": String(k === 0), text: spec.tab }, tabs);
            var holder = el("div", { "class": "v-chart-holder" + (k === 0 ? " is-on" : ""),
                                     role: "tabpanel" }, chartWrap);
            charts.push({ spec: spec, chart: buildChart(holder, spec, bundle, sample),
                          holder: holder });
            tabButtons.push(b);
            b.addEventListener("click", function () { selectTab(k); });
        });
        function selectTab(k) {
            active = k;
            charts.forEach(function (c, j) { c.holder.classList.toggle("is-on", j === k); });
            tabButtons.forEach(function (b, j) { b.setAttribute("aria-selected", String(j === k)); });
            legend.textContent = specs[k].legend;
        }
        tabs.addEventListener("keydown", function (e) {
            if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
            var k = (active + (e.key === "ArrowRight" ? 1 : specs.length - 1)) % specs.length;
            selectTab(k);
            tabButtons[k].focus();
        });
        selectTab(0);

        var note = el("p", { "class": "p-note" }, root);
        note.textContent = "prices in canadian dollars. the model learned from "
            + bundle.meta.trained_on + ", so this is what a us seller asked "
            + "in 2021, converted at that spring's exchange rate (1 usd = "
            + USD_TO_CAD + " cad). canadian dealers usually ask more.";

        // ---- controls
        var year = slider(sliderBox, "p-year", "model year", 1996, 2022, 1, 2015, String);
        var km = slider(sliderBox, "p-km", "odometer", 0, KM_MAX, 5000, 145000, kmText);
        var sel = {};
        GROUPS.forEach(function (g) {
            var available = bundle.level_order[g.v];
            var levels = g.order
                ? g.order.filter(function (lv) { return available.indexOf(lv) >= 0; })
                : available.slice();
            sel[g.v] = DEFAULTS[g.v];
            chipGroup(chipBox, g, levels, sel);
        });
        var labelOf = {};
        GROUPS.forEach(function (g) {
            labelOf[g.v] = function (lv) { return (g.text && g.text[lv]) || lv; };
        });

        function update(changedKey) {
            GROUPS.forEach(function (g) {
                var c = form.querySelector('input[name="' + g.v + '"]:checked');
                if (c) sel[g.v] = c.value;
            });
            var picked = form.querySelector('input[name="manufacturer"]:checked');
            if (picked && picked.classList.contains("p-extra")) {
                var fs = picked.closest("fieldset");
                if (!fs.classList.contains("p-open")) fs.querySelector(".p-more").click();
            }
            var kmNow = Number(km.value);
            var miles = Math.min(400000, Math.max(100, kmNow / KM_PER_MILE));
            var st = {
                age: Math.max(0, bundle.meta.posting_year - Number(year.value)),
                odo10k: miles / 10000,
                km: kmNow,
                sel: sel,
            };
            var inputs = { age: st.age, odo10k: st.odo10k, state: "__avg__" };
            for (var k in sel) inputs[k] = sel[k];
            var out = window.CarPricer.price(bundle, inputs);

            // headline
            tweenNumber(hero, usdToCad(out.price), money, 450);
            range.textContent = "likely between " + money(usdToCad(out.lo))
                + " and " + money(usdToCad(out.hi));

            // contribution bars
            var basePrice = usdToCad(Math.exp(b0) * bundle.smear);
            tweenNumber(baseVal, basePrice, money, 450);
            var ageC = ageTerm(st.age);
            rows.year.val.textContent = year.value + (st.age === 0 ? ", new" : ", " + st.age + " yr" + (st.age === 1 ? "" : "s") + " old");
            rows.year.w.textContent = signed(ageC, 3);
            setBar(rows.year, ageC);
            var odoC = odoTerm(st.odo10k);
            rows.km.val.textContent = kmText(kmNow);
            rows.km.w.textContent = signed(odoC, 3);
            setBar(rows.km, odoC);
            GROUPS.forEach(function (g) {
                var c = cats[g.v][sel[g.v]];
                var r = rows[g.v];
                r.val.textContent = labelOf[g.v](sel[g.v])
                    + (sel[g.v] === BASELINE[g.v] ? " (baseline)" : "");
                r.w.textContent = (c === 0 ? "\u00b10.000" : signed(c, 3));
                setBar(r, c);
            });
            tweenNumber(sumVal, usdToCad(out.price), money, 450);
            if (changedKey) flash(rows[changedKey]);

            // the equation, with the live numbers
            var catTotal = catSum(sel);
            eq.textContent = "log price = " + b0.toFixed(2)
                + " " + signed(ageC, 2) + " (age) " + signed(odoC, 2) + " (km) "
                + signed(catTotal, 2) + " (everything else) = "
                + out.logMean.toFixed(2) + "   →   e^" + out.logMean.toFixed(2)
                + " × " + bundle.smear.toFixed(3) + " × " + USD_TO_CAD
                + " = " + money(usdToCad(out.price)) + " cad";

            // the regression charts
            charts.forEach(function (c) {
                c.chart.update(c.spec.offset(st), c.spec.x(st));
            });
        }

        form.addEventListener("change", function (e) {
            update(e.target.name || null);
        });
        year.addEventListener("input", function () { update("year"); });
        km.addEventListener("input", function () { update("km"); });
        update(null);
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
