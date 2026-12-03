"""Nested CV: a planted signal is found, noise stays at chance, nothing leaks, workers agree."""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from fbgc_ml.cv.inner import inner_search
from fbgc_ml.cv.nested import OuterTask, nested_cv, outer_fold
from fbgc_ml.cv.splits import outer_folds
from fbgc_ml.models.logit_enet import LOGIT_ENET
from fbgc_ml.models.stepwise_aic import stepwise_spec
from fbgc_ml.modern.permutation_run import permutation_test


def pooled_auc(folds, y) -> list[float]:
    out = []
    for repeat in sorted({f.repeat for f in folds}):
        rows = [f for f in folds if f.repeat == repeat]
        test = np.concatenate([f.test for f in rows])
        probability = np.concatenate([f.probability for f in rows])
        out.append(float(roc_auc_score(y[test], probability)))
    return out


def test_every_row_is_scored_once_per_repetition(planted, small_logit) -> None:
    x, y = planted
    folds = nested_cv(small_logit, x, y, [0, 1], 4, 3, jobs=1)
    assert [(f.repeat, f.fold) for f in folds] == [(r, k) for r in (0, 1) for k in range(4)]
    for repeat in (0, 1):
        test = np.concatenate([f.test for f in folds if f.repeat == repeat])
        assert sorted(test) == list(range(len(y)))
    assert all(0.0 < f.threshold < 1.0 for f in folds)


def test_a_planted_signal_is_found_by_every_model(planted, small_logit, small_gbm) -> None:
    x, y = planted
    for spec in (small_logit, small_gbm, stepwise_spec(None)):
        assert min(pooled_auc(nested_cv(spec, x, y, [0], 4, 3, jobs=1), y)) > 0.8, spec.name


def test_pure_noise_stays_at_chance(noise) -> None:
    """The whole grid: a lone sparse point (C 0.1, L1) is biased below 0.5 on noise."""
    x, y = noise
    aucs = pooled_auc(nested_cv(LOGIT_ENET, x, y, [0, 1, 2], 5, 5, jobs=4), y)
    assert abs(float(np.mean(aucs)) - 0.5) <= 0.08


def test_garbage_test_labels_change_no_choice(planted, small_logit) -> None:
    """The leak canary: the outer test rows never reach the search or the threshold."""
    x, y = planted
    labels = outer_folds(y, 0, 4)
    garbage = y.copy()
    garbage[labels == 2] = 1 - garbage[labels == 2]
    for spec in (small_logit, stepwise_spec(None)):
        clean = outer_fold(OuterTask(spec, x, y, 0, 2, labels, 3))
        dirty = outer_fold(OuterTask(spec, x, garbage, 0, 2, labels, 3))
        assert clean.params == dirty.params and clean.threshold == dirty.threshold
        assert np.array_equal(clean.probability, dirty.probability)


def test_one_or_two_workers_give_the_same_folds(planted, small_gbm) -> None:
    x, y = planted
    one = nested_cv(small_gbm, x, y, [0, 1], 3, 3, jobs=1)
    two = nested_cv(small_gbm, x, y, [0, 1], 3, 3, jobs=2)
    for a, b in zip(one, two, strict=True):
        assert a.params == b.params and a.threshold == b.threshold
        assert np.array_equal(a.probability, b.probability)


def test_the_permutation_test_rejects_chance_on_a_planted_signal(planted, small_gbm) -> None:
    x, y = planted
    observed = {"roc_auc": pooled_auc(nested_cv(small_gbm, x, y, [0], 3, 3, 1), y)[0]}
    observed["balanced_accuracy"] = 0.75
    table, metrics = permutation_test(small_gbm, x, y, observed, (5, 3, 3), jobs=2)
    assert len(table) == 10 and set(table["metric"]) == {"roc_auc", "balanced_accuracy"}
    assert metrics["permutation.roc_auc.p"] <= 1 / 6 + 1e-12
    assert metrics["permutation.count"] == 5.0


def test_an_empty_grid_is_refused(planted, small_logit) -> None:
    x, y = planted
    with pytest.raises(ValueError, match="empty grid"):
        inner_search(small_logit, (), x, y, outer_folds(y, 0, 3), 1)
