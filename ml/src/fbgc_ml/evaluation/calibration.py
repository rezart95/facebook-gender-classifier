"""Calibration of out-of-fold probabilities, measured only (no recalibration model is kept).

- Line: the slope of the logistic recalibration logit P(y) = a + b logit p, and the
  calibration-in-the-large intercept a with the slope fixed at 1 (an offset).
- Bins: 10 equal-count bins in probability order (mean predicted, observed share of M, n).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from fbgc_ml.glm.fit import glm_fit
from fbgc_ml.glm.frame import INTERCEPT
from fbgc_ml.models.prior import clip_probability

BINS = 10
NEWTON_STEPS = 50


def calibration_intercept(y: np.ndarray, offset: np.ndarray) -> float:
    a = 0.0
    for _ in range(NEWTON_STEPS):
        mu = expit(a + offset)
        step = float((y - mu).sum() / (mu * (1.0 - mu)).sum())
        a += step
        if abs(step) < 1e-12:
            break
    return a


def calibration_line(y: np.ndarray, probability: np.ndarray) -> tuple[float, float]:
    """(calibration intercept, calibration slope); perfect calibration gives (0, 1)."""
    y = np.asarray(y, dtype=np.float64)
    lp = logit(clip_probability(probability))
    fit = glm_fit(np.column_stack([np.ones(len(lp)), lp]), y, [INTERCEPT, "logit_p"])
    return calibration_intercept(y, lp), float(fit.coefficients[1])


def calibration_bins(y: np.ndarray, probability: np.ndarray, bins: int = BINS) -> pd.DataFrame:
    order = np.argsort(np.asarray(probability), kind="stable")
    rows = []
    for number, chunk in enumerate(np.array_split(order, bins)):
        rows.append(
            {
                "bin": number,
                "mean_predicted": float(np.mean(probability[chunk])),
                "observed": float(np.mean(y[chunk])),
                "n": int(len(chunk)),
            }
        )
    return pd.DataFrame(rows, columns=["bin", "mean_predicted", "observed", "n"])
