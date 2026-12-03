"""Stratified fold labels: outer splits per repetition, inner splits per outer fold.

Outer folds depend only on the repetition and the labels, so every model and feature set sees
the same folds and their differences are paired per repetition.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold

from fbgc_ml.cv.seeds import seed


def fold_labels(y: np.ndarray, folds: int, random_state: int) -> np.ndarray:
    """One fold number (0..folds-1) per row, each fold with the class shares of `y`."""
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    labels = np.empty(len(y), dtype=np.int64)
    for fold, (_, held) in enumerate(splitter.split(np.zeros((len(y), 1)), y)):
        labels[held] = fold
    return labels


def outer_folds(y: np.ndarray, repeat: int, folds: int) -> np.ndarray:
    return fold_labels(y, folds, seed("outer", repeat))


def inner_folds(y: np.ndarray, repeat: int, outer: int, folds: int) -> np.ndarray:
    return fold_labels(y, folds, seed("inner", repeat, outer))
