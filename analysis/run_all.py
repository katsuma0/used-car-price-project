"""Run the whole pipeline: clean -> model -> figures -> validation.

Expects the raw Kaggle export at data/raw/vehicles.csv (see README).
"""

import clean
import diagnostics
import eda
import export_predictor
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
    export_predictor.main()
    print("\npipeline complete: results/, docs/figures/ and the predictor "
          "bundle are up to date")
