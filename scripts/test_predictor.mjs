// Prove docs/assets/pricer.js reproduces the statsmodels predictions in
// docs/data/predictor.json's check vectors. Run: node scripts/test_predictor.mjs
import { createRequire } from "module";
import { readFileSync } from "fs";
import { dirname, join } from "path";
import { fileURLToPath } from "url";

const here = dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const pricer = require(join(here, "..", "docs", "assets", "pricer.js"));
const bundle = JSON.parse(
    readFileSync(join(here, "..", "docs", "data", "predictor.json"), "utf8"));

let failures = 0;
for (const check of bundle.checks) {
    const got = pricer.price(bundle, check.inputs);
    const relPrice = Math.abs(got.price - check.price) / check.price;
    const relLo = Math.abs(got.lo - check.pi_lo) / check.pi_lo;
    const relHi = Math.abs(got.hi - check.pi_hi) / check.pi_hi;
    const relLog = Math.abs(got.logMean - check.log_mean);
    const ok = relPrice < 0.002 && relLo < 0.01 && relHi < 0.01 && relLog < 1e-6;
    if (!ok) failures++;
    console.log(
        `${ok ? "ok  " : "FAIL"} ${check.inputs.manufacturer} ${check.inputs.type}: ` +
        `js $${got.price.toFixed(0)} vs py $${check.price.toFixed(0)} ` +
        `(rel ${(relPrice * 100).toFixed(3)}%), ` +
        `range rel ${(relLo * 100).toFixed(3)}%/${(relHi * 100).toFixed(3)}%`);
}
if (failures) {
    console.error(`${failures} check(s) failed`);
    process.exit(1);
}
console.log("all predictor checks passed");
