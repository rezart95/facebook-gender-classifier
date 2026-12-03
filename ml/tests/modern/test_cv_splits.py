"""Seeds and stratified folds: stable, shared by every model, the class shares kept."""

import numpy as np
import pytest

from fbgc_ml.cv.runner import run_tasks
from fbgc_ml.cv.seeds import seed
from fbgc_ml.cv.splits import fold_labels, inner_folds, outer_folds


def test_seeds_are_stable_and_distinct() -> None:
    assert seed("outer", 0) == 3890229200
    assert seed("outer", 1) == 3163568000
    assert seed("inner", 0, 2) == 2289542363
    assert seed("final") == 3793249666
    assert len({seed("model", r, k) for r in range(10) for k in range(5)}) == 50


def test_outer_folds_are_stratified_and_repeatable() -> None:
    y = np.array([1] * 40 + [0] * 160)
    folds = outer_folds(y, 0, 5)
    assert np.array_equal(folds, outer_folds(y, 0, 5))
    assert not np.array_equal(folds, outer_folds(y, 1, 5))
    for fold in range(5):
        assert (folds == fold).sum() == 40
        assert y[folds == fold].sum() == 8


def test_inner_folds_depend_on_the_outer_fold() -> None:
    y = np.array([1] * 30 + [0] * 120)
    assert not np.array_equal(inner_folds(y, 0, 0, 5), inner_folds(y, 0, 1, 5))
    assert set(fold_labels(y, 3, 7)) == {0, 1, 2}


def test_tasks_come_back_in_order_with_any_number_of_workers() -> None:
    tasks = [-3, 1, -4, 1, -5, 9]  # a builtin: worker processes must be able to import it
    assert run_tasks(abs, tasks, 1) == run_tasks(abs, tasks, 2) == [3, 1, 4, 1, 5, 9]
    assert run_tasks(abs, [-3], 4) == [3]
    with pytest.raises(ValueError, match="at least 1"):
        run_tasks(abs, [1], 0)
