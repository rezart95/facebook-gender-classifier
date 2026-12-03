"""Thresholds, metrics against scikit-learn, spreads, calibration, the permutation p-value."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from fbgc_ml.evaluation.calibration import calibration_bins, calibration_line
from fbgc_ml.evaluation.metrics import baselines, binary_metrics, spread
from fbgc_ml.evaluation.permutation import permutation_p, permuted_labels
from fbgc_ml.evaluation.threshold import choose_threshold
from fbgc_ml.replication import flaws


def test_balanced_accuracy_and_accuracy_choose_different_thresholds() -> None:
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=float)
    p = np.array([0.35, 0.8, 0.3, 0.2, 0.2, 0.1, 0.1, 0.1, 0.4, 0.1])
    assert choose_threshold(y, p, "accuracy") == (0.5, 0.9)
    threshold, score = choose_threshold(y, p, "balanced_accuracy")
    assert threshold == 0.34 and score == pytest.approx(0.9375)


def test_ties_go_to_the_threshold_nearest_one_half_then_the_smaller() -> None:
    y = np.array([0.0, 1.0])
    assert choose_threshold(y, np.array([0.3, 0.7]), "accuracy")[0] == 0.5
    assert choose_threshold(y, np.array([0.41, 0.42]), "balanced_accuracy")[0] == 0.41
    assert choose_threshold(y, np.array([0.58, 0.59]), "accuracy")[0] == 0.58


def test_the_2019_threshold_is_unchanged_and_skips_missing_rows() -> None:
    y = pd.Series([0.0, 1.0, 1.0, np.nan])
    p = pd.Series([0.2, 0.7, np.nan, 0.9])
    assert flaws.choose_threshold(y, p) == (0.5, 1.0)


def test_metrics_match_scikit_learn() -> None:
    rng = np.random.default_rng(3)
    y = (rng.uniform(size=200) < 0.25).astype(int)
    p = np.clip(0.25 + 0.3 * (y - 0.25) + rng.normal(0, 0.15, 200), 0.01, 0.99)
    predicted = (p > 0.3).astype(int)
    values = binary_metrics(y, p, predicted)
    assert values["roc_auc"] == pytest.approx(roc_auc_score(y, p))
    assert values["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y, predicted))
    assert values["brier_skill"] == pytest.approx(1 - values["brier"] / (y.mean() * (1 - y.mean())))
    assert baselines(y)["baseline.always_f_accuracy"] == pytest.approx(1 - y.mean())


def test_a_spread_is_mean_sd_and_percentiles() -> None:
    out = spread([0.6, 0.7, 0.8])
    assert out["mean"] == pytest.approx(0.7) and out["sd"] == pytest.approx(0.1)
    assert out["p025"] == pytest.approx(0.605) and out["p975"] == pytest.approx(0.795)
    assert np.isnan(spread([0.5])["sd"])


def test_a_calibrated_forecast_has_intercept_0_and_slope_1() -> None:
    rng = np.random.default_rng(4)
    p = rng.uniform(0.05, 0.95, 20000)
    y = (rng.uniform(size=p.size) < p).astype(float)
    intercept, slope = calibration_line(y, p)
    assert abs(intercept) < 0.05 and abs(slope - 1.0) < 0.05
    overconfident = 1 / (1 + np.exp(-3 * np.log(p / (1 - p))))
    assert calibration_line(y, overconfident)[1] == pytest.approx(1 / 3, abs=0.03)


def test_calibration_bins_have_equal_counts() -> None:
    p = np.linspace(0.01, 0.99, 95)
    y = (p > 0.5).astype(float)
    bins = calibration_bins(y, p)
    assert bins["n"].tolist() == [10] * 5 + [9] * 5
    assert bins["bin"].tolist() == list(range(10))
    assert bins["observed"].iloc[0] == 0.0 and bins["observed"].iloc[-1] == 1.0


def test_the_permutation_p_value_counts_ties_and_adds_one() -> None:
    assert permutation_p(0.8, [0.5, 0.8, 0.9, 0.6, 0.7]) == pytest.approx(3 / 6)
    assert permutation_p(0.99, [0.5] * 5) == pytest.approx(1 / 6)
    y = np.array([1, 0, 0, 0, 1, 0])
    assert np.array_equal(permuted_labels(y, 3), permuted_labels(y, 3))
    assert permuted_labels(y, 3).sum() == 2
