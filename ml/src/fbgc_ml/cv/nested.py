"""Repeated stratified nested cross-validation: one task per (repetition, outer fold).

Per outer fold: the inner search picks a grid point, the threshold maximises balanced accuracy
on the winner's inner out-of-fold probabilities, the winner is refitted on all outer training
rows and scores the outer test rows, which never touch the search or the threshold. A model
that selects terms (stepwise_aic) selects them once on the outer training rows; its inner loop
refits only those terms, to set the threshold. `diagnostics` are the outer refit's (for a
selecting model, the selection fit's); `inner_diagnostics` are the winner's counted diagnostics
summed over its inner fits, reported as `inner.<key>`. A glm failure (`GlmError`, numpy's
`LinAlgError`) in a fold is not swallowed: it stops the run as a `FoldError` naming the
repetition and the fold.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fbgc_ml.cv.inner import inner_search
from fbgc_ml.cv.runner import run_tasks
from fbgc_ml.cv.seeds import seed
from fbgc_ml.cv.splits import inner_folds, outer_folds
from fbgc_ml.evaluation.threshold import choose_threshold
from fbgc_ml.explain.fold import FoldExplanation, explain_fold
from fbgc_ml.glm.fit import GlmError
from fbgc_ml.models.spec import ModelSpec, Params, fit_model

OBJECTIVE = "balanced_accuracy"


@dataclass(frozen=True)
class OuterTask:
    spec: ModelSpec
    x: pd.DataFrame
    y: np.ndarray
    repeat: int
    fold: int
    outer: np.ndarray  # the repetition's outer fold label per row
    inner_k: int
    explain: bool = True


@dataclass
class FoldResult:
    repeat: int
    fold: int
    test: np.ndarray  # row positions of the outer test rows
    probability: np.ndarray  # P(M) of those rows, prevalence scale
    threshold: float
    params: Params
    inner_log_loss: float
    diagnostics: dict[str, float]
    inner_diagnostics: dict[str, float]
    explanation: FoldExplanation | None


class FoldError(RuntimeError):
    """A fit failed inside one outer fold; the message names the model, repetition and fold."""


def outer_fold(task: OuterTask) -> FoldResult:
    try:
        return fit_outer_fold(task)
    except (GlmError, np.linalg.LinAlgError) as error:
        where = f"{task.spec.name}: repeat {task.repeat}, outer fold {task.fold}"
        raise FoldError(f"{where}: {type(error).__name__}: {error}") from error


def fit_outer_fold(task: OuterTask) -> FoldResult:
    spec = task.spec
    if len(spec.grid) == 0:
        raise ValueError(f"{spec.name}: empty grid")
    train = task.outer != task.fold
    x_train, y_train = task.x[train], task.y[train]
    inner = inner_folds(y_train, task.repeat, task.fold, task.inner_k)
    model_seed = seed("model", task.repeat, task.fold)
    refit = None
    grid: Sequence[Params] = spec.grid
    if spec.frozen is not None:
        refit = fit_model(spec, spec.grid[0], model_seed, x_train, y_train)
        grid = (spec.frozen(refit.estimator),)
    search = inner_search(spec, grid, x_train, y_train, inner, model_seed)
    threshold, _ = choose_threshold(y_train.astype(np.float64), search.oof, OBJECTIVE)
    if refit is None:
        refit = fit_model(spec, search.params, model_seed, x_train, y_train)
    x_test = task.x[~train]
    return FoldResult(
        repeat=task.repeat,
        fold=task.fold,
        test=np.flatnonzero(~train),
        probability=refit.predict(x_test),
        threshold=threshold,
        params=search.params,
        inner_log_loss=search.log_loss,
        diagnostics=refit.diagnostics,
        inner_diagnostics=search.diagnostics,
        explanation=explain_fold(refit, x_test) if task.explain else None,
    )


def nested_cv(
    spec: ModelSpec,
    x: pd.DataFrame,
    y: np.ndarray,
    repeats: Sequence[int],
    outer_k: int,
    inner_k: int,
    jobs: int,
    explain: bool = True,
) -> list[FoldResult]:
    """Every (repetition, outer fold) in order; the outer folds come from `outer_folds`."""
    tasks = [
        OuterTask(spec, x, y, repeat, fold, labels, inner_k, explain)
        for repeat in repeats
        for labels in [outer_folds(y, repeat, outer_k)]
        for fold in range(outer_k)
    ]
    return run_tasks(outer_fold, tasks, jobs)
