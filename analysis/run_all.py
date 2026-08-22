"""Run the whole pipeline: clean -> model -> figures -> validation.

Expects the raw Kaggle export at data/raw/vehicles.csv (see README).
"""

import clean
import diagnostics
import eda
import model
import results_figs
import validate

if __name__ == "__main__":
    clean.main()
    model.main()
    eda.main()
    diagnostics.main()
    validate.main()
    results_figs.main()
    print("\npipeline complete: results/ and docs/figures/ are up to date")
