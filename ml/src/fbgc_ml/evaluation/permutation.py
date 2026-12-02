"""Permutation test against chance (Ojala & Garriga 2010, test 1).

Each permutation shuffles the labels (the class counts stay, so stratified folds still hold);
the whole nested procedure is rerun on them. p = (C + 1) / (B + 1), where C counts the
permutations scoring at least the observed value.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from fbgc_ml.cv.seeds import seed


def permuted_labels(y: np.ndarray, permutation: int) -> np.ndarray:
    return np.random.default_rng(seed("perm", permutation)).permutation(np.asarray(y))


def permutation_p(observed: float, permuted: Sequence[float]) -> float:
    """NaN when `observed` is NaN; a NaN permuted score counts as at least the observed one."""
    if np.isnan(observed):
        return float("nan")
    scores = np.asarray(permuted, dtype=np.float64)
    return float(((~(scores < observed)).sum() + 1) / (len(scores) + 1))
