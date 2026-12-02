"""The final refit, for interpretation only (never scored).

One stratified 5-fold search over the whole population picks a grid point, refitted on
everyone. Elastic net: its standardised coefficients (SE, z and p are NaN); stepwise_aic: the
selected model's coefficient table (2a's summary.glm port). LightGBM has no coefficients.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fbgc_ml.cv.inner import inner_search
from fbgc_ml.cv.seeds import seed
from fbgc_ml.cv.splits import fold_labels
from fbgc_ml.explain.shap_native import standardised_coefficients
from fbgc_ml.glm.frame import INTERCEPT
from fbgc_ml.glm.summary import coefficient_table
from fbgc_ml.models.spec import ModelSpec, fit_model

FINAL_FOLDS = 5


def final_refit(
    spec: ModelSpec, x: pd.DataFrame, y: np.ndarray
) -> tuple[pd.DataFrame | None, dict[str, float]]:
    """(coefficients table or None, metrics `final.*`)."""
    if spec.name == "lightgbm":
        return None, {}
    final_seed = seed("final")
    if spec.frozen is not None:
        fitted = fit_model(spec, spec.grid[0], final_seed, x, y)
        table = coefficient_table(fitted.estimator.fit_)
        return table, {"final.terms": float(len(table) - 1)}
    folds = fold_labels(y, FINAL_FOLDS, final_seed)
    search = inner_search(spec, spec.grid, x, y, folds, final_seed)
    fitted = fit_model(spec, search.params, final_seed, x, y)
    beta = standardised_coefficients(fitted.estimator, x.columns)
    intercept = float(fitted.estimator[-1].intercept_[0])
    nan = np.full(len(beta) + 1, np.nan)
    table = pd.DataFrame(
        {
            "feature_key": [INTERCEPT, *beta.index.astype(str)],
            "estimate": [intercept, *beta.to_numpy()],
            "std_error": nan,
            "stat": nan,
            "p_value": nan,
        }
    )
    metrics = {f"final.param.{k}": float(v) for k, v in sorted(search.params.items())}
    return table, metrics
