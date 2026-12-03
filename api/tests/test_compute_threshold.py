"""Threshold metrics: strict inequality, edge thresholds, repeats summed and averaged."""

import numpy as np
import pandas as pd
import pytest

from fbgc_api.compute.threshold import confusion, metrics, threshold_report

LABEL = pd.Series({"S001": 1.0, "S002": 0.0, "S003": 0.0, "S004": 1.0, "S005": np.nan})


def holdout() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pid": ["S001", "S002", "S003", "S004", "S005"],
            "repeat": [0] * 5,
            "fold": [None] * 5,
            "probability": [0.9, 0.42, 0.1, 0.3, 0.8],
        }
    )


def test_a_probability_equal_to_the_threshold_is_classified_f() -> None:
    y = np.array([1.0, 0.0])
    assert confusion(y, np.array([0.5, 0.5]), 0.5) == {"tp": 0, "fp": 0, "tn": 1, "fn": 1}


def test_holdout_report_leaves_unlabelled_pids_out() -> None:
    out = threshold_report(holdout(), LABEL, 0.42)
    assert out["n"] == 4 and out["n_repeats"] == 1
    assert out["confusion"] == {"tp": 1, "fp": 0, "tn": 2, "fn": 1}
    assert out["metrics"]["accuracy"] == {"value": 0.75, "mean": 0.75, "sd": None}
    assert out["metrics"]["always_f_accuracy"]["value"] == 0.5
    assert out["metrics"]["balanced_accuracy"]["value"] == pytest.approx(0.75)


def test_edge_thresholds() -> None:
    everyone_m = threshold_report(holdout(), LABEL, 0.0)
    assert everyone_m["confusion"] == {"tp": 2, "fp": 2, "tn": 0, "fn": 0}
    assert everyone_m["metrics"]["specificity"]["value"] == 0.0
    everyone_f = threshold_report(holdout(), LABEL, 1.0)
    assert everyone_f["confusion"] == {"tp": 0, "fp": 0, "tn": 2, "fn": 2}
    assert everyone_f["metrics"]["precision"]["value"] is None
    assert everyone_f["metrics"]["f1"]["value"] == 0.0


def test_repeats_are_summed_and_averaged() -> None:
    second = holdout().assign(repeat=1, fold=[1, 2, 3, 4, 5], probability=[0.2, 0.9, 0.1, 0.8, 0.5])
    first = holdout().assign(fold=[1, 2, 3, 4, 5])
    out = threshold_report(pd.concat([first, second]), LABEL, 0.5)
    one = confusion(np.array([1.0, 0.0, 0.0, 1.0]), np.array([0.9, 0.42, 0.1, 0.3]), 0.5)
    two = confusion(np.array([1.0, 0.0, 0.0, 1.0]), np.array([0.2, 0.9, 0.1, 0.8]), 0.5)
    assert out["n_repeats"] == 2 and out["n"] == 8
    assert out["confusion"] == {key: one[key] + two[key] for key in one}
    accuracies = [metrics(one)["accuracy"], metrics(two)["accuracy"]]
    assert out["metrics"]["accuracy"]["mean"] == pytest.approx(np.mean(accuracies))
    assert out["metrics"]["accuracy"]["sd"] == pytest.approx(np.std(accuracies, ddof=1))


def test_a_nan_probability_is_dropped_not_counted_as_f() -> None:
    y = np.array([1.0, 0.0, 1.0])
    table = confusion(y, np.array([0.9, np.nan, np.nan]), 0.5)
    assert table == {"tp": 1, "fp": 0, "tn": 0, "fn": 0}
    predictions = holdout().assign(probability=[0.9, np.nan, 0.1, np.nan, 0.8])
    out = threshold_report(predictions, LABEL, 0.5)
    assert out["n"] == 2 and out["confusion"] == {"tp": 1, "fp": 0, "tn": 1, "fn": 0}
    assert out["metrics"]["accuracy"]["value"] == 1.0


def test_a_repeat_without_labelled_rows_is_dropped() -> None:
    unlabelled = holdout().assign(repeat=1, pid=["S005"] * 5)
    out = threshold_report(pd.concat([holdout(), unlabelled]), LABEL, 0.5)
    assert out["n_repeats"] == 1 and out["n"] == 4
    assert out["metrics"]["accuracy"]["sd"] is None
    all_nan = holdout().assign(repeat=1, probability=np.nan)
    assert threshold_report(pd.concat([holdout(), all_nan]), LABEL, 0.5)["n_repeats"] == 1


def test_n_is_persons_times_repeats_and_empty_input_is_null() -> None:
    twice = pd.concat([holdout(), holdout().assign(repeat=1)])
    assert threshold_report(twice, LABEL, 0.5)["n"] == 2 * 4
    empty = pd.DataFrame(columns=["pid", "repeat", "fold", "probability"])
    out = threshold_report(empty, LABEL, 0.5)
    assert out["n_repeats"] == 0 and out["n"] == 0
    assert out["confusion"] == {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    nulls = {"value": None, "mean": None, "sd": None}
    assert all(item == nulls for item in out["metrics"].values())
