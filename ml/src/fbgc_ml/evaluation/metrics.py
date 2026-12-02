"""Discrimination, classification and probability metrics for M = 1, and their baselines.

`spread` summarises one metric across repetitions: mean, SD and the 2.5% and 97.5%
percentiles. It is a spread over resampled splits, not a confidence interval.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from fbgc_ml.models.prior import clip_probability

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


def binary_metrics(
    y: np.ndarray, probability: np.ndarray, predicted: np.ndarray
) -> dict[str, float]:
    """`predicted` is the class (1 = M) each row got at its fold's threshold."""
    y = np.asarray(y, dtype=np.int64)
    truth, guess = y == 1, np.asarray(predicted, dtype=bool)
    sensitivity = float((truth & guess).sum() / truth.sum())
    specificity = float((~truth & ~guess).sum() / (~truth).sum())
    prevalence = float(y.mean())
    brier = float(brier_score_loss(y, probability))
    return {
        "roc_auc": float(roc_auc_score(y, probability)),
        "pr_auc": float(average_precision_score(y, probability)),
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "accuracy": float((truth == guess).mean()),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "brier": brier,
        "brier_skill": 1.0 - brier / (prevalence * (1.0 - prevalence)),
        "log_loss": float(log_loss(y, clip_probability(probability), labels=[0, 1])),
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
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)) if len(array) > 1 else float("nan"),
        "p025": float(np.percentile(array, 2.5)),
        "p975": float(np.percentile(array, 97.5)),
    }
