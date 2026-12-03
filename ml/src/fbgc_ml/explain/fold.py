"""What one refitted outer-fold model says about its features, on that fold's test rows only.

Per-row SHAP values stay in memory for the direction (Spearman) and are never written.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fbgc_ml.explain.shap_native import (
    linear_contributions,
    standardised_coefficients,
    tree_contributions,
)
from fbgc_ml.models.spec import FittedModel


@dataclass
class FoldExplanation:
    shap: np.ndarray | None = None  # (test rows, features), log-odds
    values: np.ndarray | None = None  # the test rows' feature values
    coefficients: pd.Series | None = None  # standardised, per feature (elastic net)
    selected: dict[str, float] | None = None  # term -> coefficient (stepwise)


def explain_fold(fitted: FittedModel, x_test: pd.DataFrame) -> FoldExplanation:
    name, model = fitted.spec.name, fitted.estimator
    values = x_test.to_numpy(dtype=np.float64)
    if name == "lightgbm":
        return FoldExplanation(shap=tree_contributions(model, x_test), values=values)
    if name == "logit_enet":
        return FoldExplanation(
            shap=linear_contributions(model, x_test),
            values=values,
            coefficients=standardised_coefficients(model, x_test.columns),
        )
    fit = model.fit_
    terms = dict(zip(fit.names[1:], fit.coefficients[1:], strict=True))
    return FoldExplanation(selected={k: float(v) for k, v in terms.items() if not np.isnan(v)})
