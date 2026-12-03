"""Discrimination, classification and probability metrics for M = 1, and their baselines.

`spread` summarises one metric across repetitions: mean, SD and the 2.5% and 97.5%
percentiles. It is a spread over resampled splits, not a confidence interval. A repetition
where the metric is undefined (NaN, say a calibration fit under separation) is skipped, and
then `n_finite` says how many repetitions the spread rests on; with none, every value is NaN.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from fbgc_ml.models.prior import clip_probability

NAN = float("nan")

METRICS = (
    "roc_auc",
    "pr_auc",
    "balanced_accuracy",
    "accuracy",
    "sensitivity",
    "specificity",
    "brier",
    "brier_skill",
    "log_loss",
)


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else NAN


def binary_metrics(
    y: np.ndarray, probability: np.ndarray, predicted: np.ndarray
) -> dict[str, float]:
    """`predicted` is the class (1 = M) each row got at its fold's threshold.

    A metric that is undefined for the rows given (no M or no F for the rates and the AUC,
    no rows at all, a constant label for the Brier skill) is NaN; this never raises.
    """
    y = np.asarray(y, dtype=np.int64)
    probability = np.asarray(probability, dtype=np.float64)
    truth, guess = y == 1, np.asarray(predicted, dtype=bool)
    n, positives = len(y), int(truth.sum())
    sensitivity = _ratio((truth & guess).sum(), positives)
    specificity = _ratio((~truth & ~guess).sum(), n - positives)
    both = 0 < positives < n
    prevalence = positives / n if n else NAN
    brier = float(brier_score_loss(y, probability)) if n else NAN
    return {
        "roc_auc": float(roc_auc_score(y, probability)) if both else NAN,
        "pr_auc": float(average_precision_score(y, probability)) if positives else NAN,
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "accuracy": _ratio((truth == guess).sum(), n),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "brier": brier,
        "brier_skill": 1.0 - brier / (prevalence * (1.0 - prevalence)) if both else NAN,
        "log_loss": (
            float(log_loss(y, clip_probability(probability), labels=[0, 1])) if n else NAN
        ),
    }


def baselines(y: np.ndarray) -> dict[str, float]:
    """Always-F accuracy, the PR-AUC of a random ranking, the Brier score of the prevalence."""
    prevalence = float(np.mean(y))
    return {
        "baseline.always_f_accuracy": 1.0 - prevalence,
        "baseline.pr_auc": prevalence,
        "baseline.brier": prevalence * (1.0 - prevalence),
    }


def spread(values: Sequence[float]) -> dict[str, float]:
    """mean, sd, p025, p975 over the finite values; `n_finite` only when some are not."""
    array = np.asarray(values, dtype=np.float64)
    finite = array[np.isfinite(array)]
    n = len(finite)
    out = {
        "mean": float(finite.mean()) if n else NAN,
        "sd": float(finite.std(ddof=1)) if n > 1 else NAN,
        "p025": float(np.percentile(finite, 2.5)) if n else NAN,
        "p975": float(np.percentile(finite, 97.5)) if n else NAN,
    }
    if n < len(array):
        out["n_finite"] = float(n)
    return out
