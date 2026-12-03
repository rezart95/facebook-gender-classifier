"""The inner loop of one outer training set: grid search by log loss, then the threshold.

For every grid point (simplest first) the inner out-of-fold probabilities are computed, each
from a model fitted on the other inner folds and prior-shifted to its own fitting rows. The
point with the lowest log loss over those probabilities wins; a tie keeps the earlier point.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from fbgc_ml.models.prior import clip_probability
from fbgc_ml.models.spec import ModelSpec, Params, fit_model


@dataclass(frozen=True)
class SearchResult:
    params: Params
    index: int  # position in the grid
    log_loss: float
    oof: np.ndarray  # inner out-of-fold P(M), one per outer training row


def inner_oof(
    spec: ModelSpec, params: Params, x: pd.DataFrame, y: np.ndarray, folds: np.ndarray, seed: int
) -> np.ndarray:
    oof = np.full(len(y), np.nan)
    for fold in np.unique(folds):
        held = folds == fold
        fitted = fit_model(spec, params, seed, x[~held], y[~held])
        oof[held] = fitted.predict(x[held])
    return oof


def inner_search(
    spec: ModelSpec,
    grid: Sequence[Params],
    x: pd.DataFrame,
    y: np.ndarray,
    folds: np.ndarray,
    seed: int,
) -> SearchResult:
    if len(grid) == 0:
        raise ValueError(f"{spec.name}: empty grid")
    best: SearchResult | None = None
    for index, params in enumerate(grid):
        oof = inner_oof(spec, params, x, y, folds, seed)
        loss = float(log_loss(y, clip_probability(oof), labels=[0, 1]))
        if best is None or loss < best.log_loss:
            best = SearchResult(params, index, loss, oof)
    assert best is not None
    return best
