"""What every model of the 2026 comparison provides, and one fit-and-predict step.

A `ModelSpec` names a model, its grid (ordered simplest first), whether it uses balanced class
weights (then predictions are prior-shifted back to the fitting rows' prevalence), how to build
an estimator from a grid point and a seed, and which diagnostics it reports. A spec that
`selects` (stepwise_aic) picks its terms once per outer training set; `frozen` turns the fitted
estimator into the grid point that refits only those terms.
Convergence warnings are counted, never silenced. `COUNTS` names the diagnostics that count
events (as opposed to sizes such as `n_features`): summed over a grid point's inner fits, they
are reported per outer fold as `inner.<key>`.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from fbgc_ml.models.prior import prior_shift

Params = dict[str, Any]
COUNTS = ("convergence_warnings", "terms_dropped", "glm_not_converged")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    grid: tuple[Params, ...]
    balanced: bool
    build: Callable[[Params, int], Any]
    diagnostics: Callable[[Any], dict[str, float]]
    frozen: Callable[[Any], Params] | None = None  # set for models that select terms

    @property
    def selects(self) -> bool:
        return self.frozen is not None


@dataclass
class FittedModel:
    spec: ModelSpec
    estimator: Any
    prevalence: float  # share of M in the fitting rows
    diagnostics: dict[str, float]

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """P(M) on the prevalence scale of the fitting rows."""
        raw = np.asarray(self.estimator.predict_proba(x))[:, 1]
        return prior_shift(raw, self.prevalence) if self.spec.balanced else raw


def fit_model(
    spec: ModelSpec, params: Params, seed: int, x: pd.DataFrame, y: np.ndarray
) -> FittedModel:
    estimator = spec.build(params, seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        estimator.fit(x, y)
    converge = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    for other in caught:
        if not issubclass(other.category, ConvergenceWarning):
            warnings.warn_explicit(other.message, other.category, other.filename, other.lineno)
    diagnostics = {"convergence_warnings": float(converge), **spec.diagnostics(estimator)}
    return FittedModel(spec, estimator, float(np.mean(y)), diagnostics)
