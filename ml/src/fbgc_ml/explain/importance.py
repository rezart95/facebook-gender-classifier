"""Importance rows (feature_key, measure, value, lo, hi) aggregated over the outer fits.

- shap_mean_abs: mean |phi| per fit, then mean and 2.5/97.5% across fits;
- shap_direction: Spearman correlation of feature value and phi over the pooled test rows;
- coef_mean / nonzero_share: standardised coefficient across fits (elastic net);
- step_freq / step_positive_share: share of fits selecting a term, and of those with a
  positive coefficient (stepwise; also the bootstrap frequencies of `stability`).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.stats import spearmanr

from fbgc_ml.explain.fold import FoldExplanation

COLUMNS = ["feature_key", "measure", "value", "lo", "hi"]
NAN = float("nan")


def rows(
    measure: str,
    keys: Sequence[str],
    value: npt.ArrayLike,
    lo: npt.ArrayLike | None = None,
    hi: npt.ArrayLike | None = None,
) -> pd.DataFrame:
    count = len(keys)
    return pd.DataFrame(
        {
            "feature_key": list(keys),
            "measure": measure,
            "value": np.asarray(value, dtype=np.float64),
            "lo": np.full(count, NAN) if lo is None else np.asarray(lo, dtype=np.float64),
            "hi": np.full(count, NAN) if hi is None else np.asarray(hi, dtype=np.float64),
        },
        columns=COLUMNS,
    )


def across(measure: str, keys: Sequence[str], per_fit: np.ndarray) -> pd.DataFrame:
    """per_fit: (fits, features)."""
    return rows(
        measure,
        keys,
        per_fit.mean(axis=0),
        np.percentile(per_fit, 2.5, axis=0),
        np.percentile(per_fit, 97.5, axis=0),
    )


def direction(values: np.ndarray, shap: np.ndarray) -> np.ndarray:
    out = np.full(values.shape[1], NAN)
    for j in range(values.shape[1]):
        seen = ~np.isnan(values[:, j])
        a, b = values[seen, j], shap[seen, j]
        if seen.sum() > 2 and np.ptp(a) > 0 and np.ptp(b) > 0:
            out[j] = float(spearmanr(a, b).statistic)
    return out


def selection_rows(selections: Sequence[dict[str, float]], keys: Sequence[str]) -> pd.DataFrame:
    fits = len(selections)
    chosen = np.array([[key in s for key in keys] for s in selections], dtype=bool)
    positive = np.array([[s.get(key, 0.0) > 0 for key in keys] for s in selections], dtype=bool)
    picked = chosen.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(picked > 0, positive.sum(axis=0) / picked, NAN)
    return pd.concat(
        [rows("step_freq", keys, picked / fits), rows("step_positive_share", keys, share)],
        ignore_index=True,
    )


def importance_table(explanations: Sequence[FoldExplanation], keys: Sequence[str]) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    shap = [e for e in explanations if e.shap is not None and e.values is not None]
    if shap:
        per_fit = np.vstack([np.abs(e.shap).mean(axis=0) for e in shap if e.shap is not None])
        parts.append(across("shap_mean_abs", keys, per_fit))
        pooled_values = np.vstack([e.values for e in shap if e.values is not None])
        pooled_shap = np.vstack([e.shap for e in shap if e.shap is not None])
        parts.append(rows("shap_direction", keys, direction(pooled_values, pooled_shap)))
    coefficients = [e.coefficients for e in explanations if e.coefficients is not None]
    if coefficients:
        per_fit = np.vstack([c.to_numpy() for c in coefficients])
        parts.append(across("coef_mean", keys, per_fit))
        parts.append(rows("nonzero_share", keys, (per_fit != 0).mean(axis=0)))
    selected = [e.selected for e in explanations if e.selected is not None]
    if selected:
        parts.append(selection_rows(selected, keys))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)
