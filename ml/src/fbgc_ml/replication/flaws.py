"""What the 2019 model got wrong, measured as metrics.

- Near-separation: the largest |estimate| / SE, the largest |estimate| and SE, the share of
  training rows fitted below 1e-6 or above 1 - 1e-6, and glm's own warnings.
- The threshold leak: 0.42 was chosen on the test set. A threshold chosen by 10-fold CV on
  the training rows (the selected terms refitted per fold, seed 2026) is scored once on test.
- Odds ratios: exp(beta) and, for proportions, exp(0.01 beta) - the thesis called them
  hazard ratios.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from fbgc_ml.glm.fit import GlmFit
from fbgc_ml.glm.frame import INTERCEPT, fit_terms
from fbgc_ml.glm.summary import coefficient_table
from fbgc_ml.replication.scoring import THRESHOLDS, accuracy, confusion, predict_probability

CV_SEED = 2026
CV_FOLDS = 10
EXTREME = 1e-6


def separation_metrics(fit: GlmFit) -> dict[str, float]:
    table = coefficient_table(fit)
    estimated = table[table["std_error"].notna()]
    ratio = (estimated["estimate"].abs() / estimated["std_error"]).max()
    extreme = (fit.fitted < EXTREME) | (fit.fitted > 1 - EXTREME)
    return {
        "separation.max_abs_z": float(ratio),
        "separation.max_abs_estimate": float(estimated["estimate"].abs().max()),
        "separation.max_std_error": float(estimated["std_error"].max()),
        "separation.share_fitted_extreme": float(extreme.mean()),
        "glm.converged": float(fit.converged),
        "glm.iterations": float(fit.iterations),
        "glm.warning_fitted_zero_one": float(fit.fitted_at_zero_or_one),
        "glm.aliased_terms": float(len(fit.aliased)),
    }


def odds_ratios(fit: GlmFit) -> dict[str, float]:
    out = {}
    for name, beta in zip(fit.names, fit.coefficients, strict=True):
        if name == INTERCEPT or np.isnan(beta):
            continue
        out[f"or.{name}"] = float(np.exp(beta))
        out[f"or01.{name}"] = float(np.exp(0.01 * beta))
    return out


def fold_of(n: int, folds: int = CV_FOLDS, seed: int = CV_SEED) -> np.ndarray:
    return np.random.default_rng(seed).permutation(n) % folds


def choose_threshold(y: pd.Series, probability: pd.Series) -> tuple[float, float]:
    """The accuracy-maximising threshold on 0.01..0.99; ties go to the one nearest 0.5, and
    equidistant ties (0.42 and 0.58) to the smaller. The distance is rounded: on the 0.01 grid
    the two distances differ only by float noise."""
    scores = [
        (accuracy(confusion(y, probability, float(t))), -round(abs(t - 0.5), 6), -t)
        for t in THRESHOLDS
    ]
    best = max(range(len(THRESHOLDS)), key=lambda i: scores[i])
    return float(THRESHOLDS[best]), scores[best][0]


def cv_threshold(
    train: pd.DataFrame, response: str, terms: Sequence[str]
) -> tuple[float, float, pd.Series]:
    """(threshold, out-of-fold accuracy, out-of-fold probabilities) from 10-fold CV."""
    folds = fold_of(len(train))
    oof = pd.Series(np.nan, index=train.index, name="probability")
    for fold in range(CV_FOLDS):
        held = folds == fold
        fit = fit_terms(train[~held], response, terms)
        oof[held] = predict_probability(fit, train[held]).to_numpy()
    threshold, oof_accuracy = choose_threshold(train[response], oof)
    return threshold, oof_accuracy, oof


def balance_metrics(y_test: pd.Series, probability: pd.Series) -> dict[str, float]:
    scored = probability.notna()
    return {
        "test.n": float(len(y_test)),
        "test.n_m": float((y_test == 1.0).sum()),
        "test.n_scored": float(scored.sum()),
        "test.n_m_scored": float(((y_test == 1.0) & scored).sum()),
        "test.n_f_scored": float(((y_test == 0.0) & scored).sum()),
    }
