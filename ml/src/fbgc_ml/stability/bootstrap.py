"""Bootstrap stepwise: the 2019 selection rerun on resamples drawn with replacement.

Resample b uses `default_rng(seed("boot", b))`; each resample is median-imputed from its own
rows, gets 2a's candidate columns on those rows and runs `step()` from the null model
(max_steps 1000), exactly as `StepwiseAic.fit` does. The stop reason is kept per resample.
A resample whose glm fit fails (`GlmError`, numpy's `LinAlgError`) is kept with the stop reason
`glm_error` and no terms, so one bad draw neither aborts the run nor goes unseen; the full-data
selection has no such fallback and raises.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fbgc_ml.cv.runner import run_tasks
from fbgc_ml.cv.seeds import seed
from fbgc_ml.glm.fit import GlmError
from fbgc_ml.models.stepwise_aic import StepwiseAic

GLM_ERROR = "glm_error"


@dataclass(frozen=True)
class Selection:
    terms: dict[str, float]  # selected term -> coefficient
    stopped: str
    candidates: int


@dataclass(frozen=True)
class BootstrapTask:
    x: pd.DataFrame
    y: np.ndarray
    resample: int | None  # None: the full data
    max_columns: int | None


def select(task: BootstrapTask) -> Selection:
    x, y = task.x, task.y
    if task.resample is not None:
        rows = np.random.default_rng(seed("boot", task.resample)).integers(0, len(y), len(y))
        x, y = x.iloc[rows], y[rows]
    try:
        model = StepwiseAic(max_columns=task.max_columns).fit(x, y)
    except (GlmError, np.linalg.LinAlgError) as error:
        if task.resample is None:
            reason = f"{type(error).__name__}: {error}"
            raise RuntimeError(f"bootstrap stepwise, full-data selection: {reason}") from error
        return Selection({}, GLM_ERROR, 0)
    assert model.result_ is not None
    fit = model.fit_
    terms = {
        str(name): float(value)
        for name, value in zip(fit.names[1:], fit.coefficients[1:], strict=True)
    }
    return Selection(terms, model.result_.stopped, len(model.candidates_))


def finished(selections: Sequence[Selection]) -> list[Selection]:
    """The resamples whose selection ran to the end (not stopped by a glm error)."""
    return [s for s in selections if s.stopped != GLM_ERROR]


def bootstrap_selections(
    x: pd.DataFrame, y: np.ndarray, resamples: int, max_columns: int | None, jobs: int
) -> tuple[Selection, list[Selection]]:
    """(the full-data selection, one selection per resample, in resample order)."""
    tasks = [BootstrapTask(x, y, None, max_columns)]
    tasks += [BootstrapTask(x, y, b, max_columns) for b in range(resamples)]
    selections = run_tasks(select, tasks, jobs)
    return selections[0], selections[1:]
