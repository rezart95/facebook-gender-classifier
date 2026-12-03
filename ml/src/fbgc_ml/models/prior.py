"""Back from balanced class weights to the prevalence scale (prior shift).

A model fitted with balanced weights estimates odds as if both classes were equally common;
logit p + logit(pi), with pi the share of M in the rows it was fitted on, puts the probability
back on the prevalence scale. The shift is monotone: rankings and thresholded classes keep
their order, while calibration and Brier change.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

EPSILON = 1e-15


def clip_probability(probability: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(probability, dtype=np.float64), EPSILON, 1.0 - EPSILON)


def prior_shift(probability: np.ndarray, prevalence: float) -> np.ndarray:
    if not 0.0 < prevalence < 1.0:
        raise ValueError("the prevalence must lie strictly between 0 and 1")
    return expit(logit(clip_probability(probability)) + logit(prevalence))
