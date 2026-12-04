"""Degenerate inputs of the evaluation helpers: undefined metrics are NaN, never an error."""

import warnings

import numpy as np
import pandas as pd
import pytest

from fbgc_ml.evaluation.calibration import calibration_bins, calibration_intercept, calibration_line
from fbgc_ml.evaluation.metrics import METRICS, binary_metrics
from fbgc_ml.evaluation.permutation import permutation_p
from fbgc_ml.evaluation.threshold import choose_threshold

UNDEFINED_ONE_CLASS = {"roc_auc", "balanced_accuracy", "brier_skill"}


@pytest.mark.parametrize("label", [0, 1])
def test_a_single_class_gives_nan_for_the_undefined_metrics_only(label: int) -> None:
    y = np.full(6, label)
    p = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9])
    values = binary_metrics(y, p, p > 0.5)
    assert set(values) == set(METRICS)
    assert all(np.isnan(values[name]) for name in UNDEFINED_ONE_CLASS)
    assert np.isnan(values["specificity" if label else "sensitivity"])
    assert values["accuracy"] == pytest.approx(0.5)
    assert np.isfinite(values["brier"]) and np.isfinite(values["log_loss"])


def test_no_rows_gives_nan_for_every_metric() -> None:
    empty = np.array([])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        values = binary_metrics(empty, empty, empty)
    assert set(values) == set(METRICS) and all(np.isnan(v) for v in values.values())


def test_balanced_accuracy_ties_that_are_equal_in_fractions_use_the_rule() -> None:
    """63 M and 261 F: (40/63 + 216/261) and (33/63 + 245/261) are equal as fractions, but the
    floats differ in the last place; the rule (nearest 0.5) must decide, not the noise."""
    y = np.array([1.0] * 63 + [0.0] * 261)
    groups = [(0.95, 33), (0.45, 7), (0.005, 23 + 216), (0.85, 29), (0.99, 16)]
    p = np.concatenate([np.full(count, value) for value, count in groups])
    assert choose_threshold(y, p, "balanced_accuracy")[0] == 0.44


def test_a_nan_permutation_score_is_conservative_and_a_nan_observed_is_nan() -> None:
    assert permutation_p(0.8, [0.5, np.nan, 0.9]) == pytest.approx(3 / 4)
    assert np.isnan(permutation_p(np.nan, [0.5, 0.9]))


def test_calibration_bins_accept_a_pid_indexed_series_and_skip_missing_rows() -> None:
    index = [f"s{i}" for i in range(95)]
    p = pd.Series(np.linspace(0.01, 0.99, 95), index=index).sample(frac=1, random_state=0)
    y = (p > 0.5).astype(float)
    bins = calibration_bins(y, p)
    assert bins["n"].tolist() == [10] * 5 + [9] * 5
    assert bins["observed"].iloc[0] == 0.0 and bins["observed"].iloc[-1] == 1.0
    p.iloc[0], y.iloc[1] = np.nan, np.nan
    assert calibration_bins(y, p)["n"].sum() == 93


def test_fewer_rows_than_bins_give_fewer_bins_without_a_warning() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bins = calibration_bins(np.array([0.0, 1.0, 1.0]), np.array([0.2, 0.6, 0.8]))
        none = calibration_bins(np.array([]), np.array([]))
    assert bins["n"].tolist() == [1, 1, 1] and bins["bin"].tolist() == [0, 1, 2]
    assert len(none) == 0 and list(none.columns) == ["bin", "mean_predicted", "observed", "n"]


def test_calibration_is_nan_when_the_fit_separates_or_has_one_class() -> None:
    p = np.linspace(0.05, 0.95, 40)
    intercept, slope = calibration_line((p > 0.5).astype(float), p)
    assert np.isnan(intercept) and np.isnan(slope)
    for y in (np.zeros(40), np.ones(40), np.array([])):
        out = calibration_line(y, p[: len(y)])
        assert np.isnan(out[0]) and np.isnan(out[1])


def test_saturated_probabilities_give_nan_without_a_warning() -> None:
    """mu (1 - mu) sums to exactly 0 for a huge offset: no division, NaN, no RuntimeWarning."""
    y = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 0.0])
    huge = np.array([-800.0, 800.0, 800.0, -800.0, 800.0, 800.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(calibration_intercept(y, huge))
        for edge in (1e-12, 1.0 - 1e-12, 0.0, 1.0):
            for p in (np.where(y == 1.0, edge, 1.0 - edge), np.where(y == 1.0, 1.0 - edge, edge)):
                assert np.isnan(calibration_line(y, p)[0])  # the slope is not asserted here
