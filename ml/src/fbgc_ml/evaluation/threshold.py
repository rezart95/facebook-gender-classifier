"""The classification threshold, chosen on 0.01..0.99 by accuracy or balanced accuracy.

A row is classified M when its probability is strictly above the threshold. Ties go to the
threshold nearest 0.5, and equidistant ties (0.42 and 0.58) to the smaller; the distance is
rounded because on the 0.01 grid the two distances differ only by float noise, and so is the
score (12 places): equal fractions such as 40/63 + 216/261 and 33/63 + 245/261 differ in the
last float place and must tie. Rows with a
missing label or probability are left out (R's `table()`).
"""

from __future__ import annotations

from typing import Literal

import numpy as np

THRESHOLDS = np.round(np.arange(1, 100) / 100, 2)
Objective = Literal["accuracy", "balanced_accuracy"]


def counts(y: np.ndarray, probability: np.ndarray, threshold: float) -> tuple[int, int, int, int]:
    """(tp, fp, tn, fn) on the rows where both the label and the probability are present."""
    scored = ~np.isnan(y) & ~np.isnan(probability)
    truth, guess = y[scored] == 1.0, probability[scored] > threshold
    return (
        int((truth & guess).sum()),
        int((~truth & guess).sum()),
        int((~truth & ~guess).sum()),
        int((truth & ~guess).sum()),
    )


def score(table: tuple[int, int, int, int], objective: Objective) -> float:
    tp, fp, tn, fn = table
    if objective == "accuracy":
        total = tp + fp + tn + fn
        return (tp + tn) / total if total else float("nan")
    if tp + fn == 0 or tn + fp == 0:
        return float("nan")
    return (tp / (tp + fn) + tn / (tn + fp)) / 2


def choose_threshold(
    y: np.ndarray, probability: np.ndarray, objective: Objective
) -> tuple[float, float]:
    """(threshold, its score) maximising `objective`, with the tie rule above."""
    y = np.asarray(y, dtype=np.float64)
    probability = np.asarray(probability, dtype=np.float64)
    scores = [score(counts(y, probability, float(t)), objective) for t in THRESHOLDS]
    keys = [
        (round(value, 12), -round(abs(t - 0.5), 6), -t)
        for t, value in zip(THRESHOLDS, scores, strict=True)
    ]
    best = max(range(len(THRESHOLDS)), key=lambda i: keys[i])
    return float(THRESHOLDS[best]), scores[best]
