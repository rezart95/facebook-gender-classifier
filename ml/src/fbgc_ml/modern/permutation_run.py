"""The permutation test of one model on the `all` set: the whole nested procedure on permuted
labels, with repetition 0's fold seeds, once per permutation (parallel over permutations).

stepwise_aic is not permuted: B permutations would cost B x 5 step() runs over every
candidate (about 6 minutes each on the synthetic deck).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fbgc_ml.cv.nested import FoldError, nested_cv
from fbgc_ml.cv.runner import run_tasks
from fbgc_ml.evaluation.metrics import binary_metrics
from fbgc_ml.evaluation.permutation import permutation_p, permuted_labels
from fbgc_ml.models.spec import ModelSpec

PERMUTED_MODELS = frozenset({"logit_enet", "lightgbm"})
STATISTICS = ("roc_auc", "balanced_accuracy")


@dataclass(frozen=True)
class PermutationTask:
    spec: ModelSpec
    x: pd.DataFrame
    y: np.ndarray
    permutation: int
    outer_k: int
    inner_k: int


def pooled_statistics(
    spec: ModelSpec, x: pd.DataFrame, y: np.ndarray, outer_k: int, inner_k: int
) -> dict[str, float]:
    folds = nested_cv(spec, x, y, [0], outer_k, inner_k, jobs=1, explain=False)
    probability = np.empty(len(y))
    predicted = np.empty(len(y), dtype=np.int64)
    for result in folds:
        probability[result.test] = result.probability
        predicted[result.test] = result.probability > result.threshold
    values = binary_metrics(y, probability, predicted)
    return {name: values[name] for name in STATISTICS}


def one_permutation(task: PermutationTask) -> dict[str, float]:
    y = permuted_labels(task.y, task.permutation)
    try:
        return pooled_statistics(task.spec, task.x, y, task.outer_k, task.inner_k)
    except FoldError as error:  # the fold message says "repeat 0": add which permutation it was
        raise FoldError(f"permutation {task.permutation}: {error}") from error


def permutation_test(
    spec: ModelSpec,
    x: pd.DataFrame,
    y: np.ndarray,
    observed: dict[str, float],
    shape: tuple[int, int, int],
    jobs: int,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """shape = (permutations, outer folds, inner folds); `observed` holds repetition 0's
    pooled statistics. Returns the permutation table and the `permutation.*` metrics."""
    count, outer_k, inner_k = shape
    tasks = [PermutationTask(spec, x, y, b, outer_k, inner_k) for b in range(count)]
    scores = run_tasks(one_permutation, tasks, jobs)
    table = pd.DataFrame(
        [
            {"permutation": b, "metric": name, "value": values[name]}
            for b, values in enumerate(scores)
            for name in STATISTICS
        ],
        columns=["permutation", "metric", "value"],
    )
    metrics = {"permutation.count": float(count)}
    for name in STATISTICS:
        metrics[f"permutation.{name}.observed"] = observed[name]
        metrics[f"permutation.{name}.p"] = permutation_p(
            observed[name], [values[name] for values in scores]
        )
    return table, metrics
