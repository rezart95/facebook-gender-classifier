"""Quick stratified k-fold CV of a fixed set of terms: exploratory, never a model choice.

The visitor chose the features after seeing the data, so nothing is selected inside the folds
and the numbers are labelled exploratory. Folds are stratified by class with seed 2026; each fold
refits the terms with the 2a `glm.fit` port and scores the held-out rows.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from fbgc_ml.glm.fit import GlmError
from fbgc_ml.glm.frame import fit_terms
from fbgc_ml.replication.flaws import CV_SEED
from fbgc_ml.replication.model_run import RESPONSE
from fbgc_ml.replication.scoring import predict_probability

FIT_ERRORS = (GlmError, np.linalg.LinAlgError, ValueError)
SCORES = ("roc_auc", "accuracy", "balanced_accuracy", "brier", "always_f_accuracy")
NOTE = "exploratory: the features were chosen after seeing the data; no selection inside folds"


def stratified_folds(y: np.ndarray, k: int, seed: int = CV_SEED) -> np.ndarray:
    """A fold number per row; each class is shuffled and dealt round-robin over the k folds."""
    rng = np.random.default_rng(seed)
    folds = np.empty(len(y), dtype=int)
    for value in (0.0, 1.0):
        members = rng.permutation(np.flatnonzero(y == value))
        folds[members] = np.arange(len(members)) % k
    return folds


def roc_auc(y: np.ndarray, probability: np.ndarray) -> float:
    """The Mann-Whitney form: P(score of an M > score of an F), ties counted half."""
    positives, negatives = int((y == 1.0).sum()), int((y == 0.0).sum())
    if not positives or not negatives:
        return float("nan")
    ranks = rankdata(probability)
    u = ranks[y == 1.0].sum() - positives * (positives + 1) / 2
    return float(u / (positives * negatives))


def scores(truth: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    """Metrics of the out-of-fold probabilities at 0.5 (NaN when nothing was scored)."""
    if not len(truth):
        return dict.fromkeys(SCORES, float("nan"))
    guess, male = probability > 0.5, truth == 1.0
    sensitivity = float(guess[male].mean()) if male.any() else np.nan
    specificity = float((~guess)[~male].mean()) if (~male).any() else np.nan
    return {
        "roc_auc": roc_auc(truth, probability),
        "accuracy": float((guess == male).mean()),
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "brier": float(np.mean((probability - truth) ** 2)),
        "always_f_accuracy": float((~male).mean()),
    }


def quick_cv(frame: pd.DataFrame, features: Sequence[str], k: int) -> dict[str, Any]:
    """`frame` holds complete rows of `features` and `y` (1 for M, 0 for F)."""
    y = frame[RESPONSE].to_numpy(dtype=float)
    folds = stratified_folds(y, k)
    oof = np.full(len(frame), np.nan)
    failed = warned = 0
    for fold in range(k):
        held = folds == fold
        try:
            fit = fit_terms(frame[~held], RESPONSE, features)
        except FIT_ERRORS:
            failed += 1
            continue
        warned += bool(fit.warnings)
        oof[held] = predict_probability(fit, frame[held]).to_numpy()
    scored = ~np.isnan(oof)
    return {
        "folds": k,
        "folds_failed": failed,
        "folds_with_warnings": warned,
        "n_scored": int(scored.sum()),
        **scores(y[scored], oof[scored]),
        "exploratory": True,
        "note": NOTE,
    }
