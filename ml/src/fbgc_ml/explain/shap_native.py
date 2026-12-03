"""SHAP values without the `shap` package, in log-odds, one column per input feature.

- LightGBM: TreeSHAP from `predict(x, pred_contrib=True)`; the last column is the base value.
- Elastic net: phi_j = beta_j (z_j - mean of z_j on the training rows) on the standardised
  design; StandardScaler centres the training rows, so that mean is 0 and phi_j = beta_j z_j.
  A missing-indicator column's phi is added to its feature's.
Additivity (contributions + base value = raw margin, to 1e-6) is checked on every call.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

INDICATOR = "missingindicator_"
ADDITIVITY = 1e-6


class AdditivityError(AssertionError):
    """SHAP contributions do not add up to the model's margin."""


def check_additive(contributions: np.ndarray, base: np.ndarray, margin: np.ndarray) -> None:
    gap = np.abs(contributions.sum(axis=1) + base - margin)
    if gap.size and not float(gap.max()) <= ADDITIVITY:  # a NaN gap fails too
        raise AdditivityError(f"SHAP contributions miss the margin by {float(gap.max()):.3g}")


def tree_contributions(model: Any, x: pd.DataFrame) -> np.ndarray:
    full = np.asarray(model.predict(x, pred_contrib=True))
    check_additive(full[:, :-1], full[:, -1], np.asarray(model.predict(x, raw_score=True)))
    return full[:, :-1]


def feature_of(name: str) -> str:
    return name.removeprefix(INDICATOR)


def linear_contributions(pipeline: Any, x: pd.DataFrame) -> np.ndarray:
    design = pipeline[:-1]
    z = np.asarray(design.transform(x), dtype=np.float64)
    logit = pipeline[-1]
    beta, intercept = logit.coef_[0], float(logit.intercept_[0])
    phi = z * beta
    margin = np.asarray(pipeline.decision_function(x))
    check_additive(phi, np.full(len(x), intercept), margin)
    position = {key: i for i, key in enumerate(x.columns)}
    out = np.zeros((len(x), x.shape[1]))
    for j, name in enumerate(design.get_feature_names_out()):
        out[:, position[feature_of(str(name))]] += phi[:, j]
    return out


def standardised_coefficients(pipeline: Any, columns: pd.Index) -> pd.Series:
    """The coefficient of each feature's own standardised column (0 if dropped as constant)."""
    names = [str(n) for n in pipeline[:-1].get_feature_names_out()]
    beta = pipeline[-1].coef_[0]
    own = {name: float(b) for name, b in zip(names, beta, strict=True) if name in columns}
    return pd.Series([own.get(str(c), 0.0) for c in columns], index=columns, dtype="float64")
