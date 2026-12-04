"""Calibration of out-of-fold probabilities, measured only (no recalibration model is kept).

- Line: the slope of the logistic recalibration logit P(y) = a + b logit p, and the
  calibration-in-the-large intercept a with the slope fixed at 1 (an offset).
- Bins: 10 equal-count bins in probability order (mean predicted, observed share of M, n).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from fbgc_ml.glm.fit import GlmError, glm_fit
from fbgc_ml.glm.frame import INTERCEPT
from fbgc_ml.models.prior import clip_probability

BINS = 10
NEWTON_STEPS = 50
NAN = float("nan")
COLUMNS = ["bin", "mean_predicted", "observed", "n"]


def _complete(y: np.ndarray, probability: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Both inputs as float arrays (positional, so a pid-indexed Series stays aligned), without
    the rows where the label or the probability is missing."""
    y = np.asarray(y, dtype=np.float64)
    probability = np.asarray(probability, dtype=np.float64)
    keep = ~np.isnan(y) & ~np.isnan(probability)
    return y[keep], probability[keep]


def calibration_intercept(y: np.ndarray, offset: np.ndarray) -> float:
    """Newton fit of the intercept with the slope fixed at 1; NaN if it does not converge
    (one class only: the intercept runs off to infinity) or the predictions are saturated
    (no curvature left: the step has no finite value)."""
    a = 0.0
    for _ in range(NEWTON_STEPS):
        mu = expit(a + offset)
        curvature = float((mu * (1.0 - mu)).sum())
        if curvature <= 0.0:
            return NAN
        step = float((y - mu).sum()) / curvature
        if not np.isfinite(step):
            return NAN
        a += step
        if abs(step) < 1e-12:
            return a
    return NAN


def calibration_line(y: np.ndarray, probability: np.ndarray) -> tuple[float, float]:
    """(calibration intercept, calibration slope); perfect calibration gives (0, 1).

    (NaN, NaN) when the recalibration fit is undefined: one class only, too few rows, no
    convergence, or separation (glm.fit stopped at a boundary or fitted 0 or 1). The two are
    separate fits: the slope comes from the logistic recalibration, the intercept from a fit with
    the slope fixed at 1, so (NaN, slope) is possible: the slope stands when only the
    calibration-in-the-large fit is undefined (saturated predictions).
    """
    y, probability = _complete(y, probability)
    if len(y) < 2 or y.min() == y.max():
        return NAN, NAN
    lp = logit(clip_probability(probability))
    try:
        fit = glm_fit(np.column_stack([np.ones(len(lp)), lp]), y, [INTERCEPT, "logit_p"])
    except GlmError:
        return NAN, NAN
    if not fit.converged or fit.boundary or fit.fitted_at_zero_or_one:
        return NAN, NAN
    slope = float(fit.coefficients[1])
    return (calibration_intercept(y, lp), slope) if np.isfinite(slope) else (NAN, NAN)


def calibration_bins(y: np.ndarray, probability: np.ndarray, bins: int = BINS) -> pd.DataFrame:
    """Equal-count bins over the complete rows; with fewer rows than bins, one row per bin."""
    y, probability = _complete(y, probability)
    order = np.argsort(probability, kind="stable")
    rows = [
        {
            "bin": number,
            "mean_predicted": float(np.mean(probability[chunk])),
            "observed": float(np.mean(y[chunk])),
            "n": int(len(chunk)),
        }
        for number, chunk in enumerate(np.array_split(order, min(bins, len(order)) or 1))
        if len(chunk)
    ]
    return pd.DataFrame(rows, columns=COLUMNS)
