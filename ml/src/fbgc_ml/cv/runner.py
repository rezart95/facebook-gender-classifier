"""Run independent tasks in worker processes and return their results in task order.

Each task carries its own seed and every estimator is single-threaded, so the output does not
depend on the number of workers. `jobs == 1` runs in this process (no pool).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import cast

from joblib import Parallel, delayed


def run_tasks[T, R](function: Callable[[T], R], tasks: Sequence[T], jobs: int) -> list[R]:
    if jobs < 1:
        raise ValueError("jobs must be at least 1")
    if jobs == 1 or len(tasks) <= 1:
        return [function(task) for task in tasks]
    parallel = Parallel(n_jobs=min(jobs, len(tasks)), backend="loky")
    return cast(list[R], list(parallel(delayed(function)(task) for task in tasks)))
