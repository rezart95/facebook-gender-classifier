"""The 2019 split, candidate columns and R-style test scoring."""

import numpy as np
import pandas as pd

from fbgc_ml.glm.frame import fit_terms
from fbgc_ml.replication.design import candidate_columns, r_split
from fbgc_ml.replication.scoring import (
    THRESHOLDS,
    accuracy,
    always_f_accuracy,
    best_thresholds,
    confusion,
    predict_probability,
    threshold_table,
)
from fbgc_ml.rsample.sample import SampleKind


def test_the_2019_split_has_70_test_rows_under_both_kinds() -> None:
    for kind in SampleKind:
        split = r_split(324, kind)
        assert split.is_test.sum() == 70 and split.train.sum() == 254
        assert split.is_test[np.array(split.test_positions) - 1].all()
    assert r_split(324, SampleKind.REJECTION).test_positions[:3] == [11, 308, 95]
    assert r_split(324, SampleKind.ROUNDING).test_positions[:3] == [230, 142, 65]


def test_candidates_follow_r_is_numeric_and_unique_with_na() -> None:
    table = pd.DataFrame(
        {
            "num": [1.0, 2.0, 3.0, 4.0],
            "text": ["a", "b", "c", "d"],
            "flag": [True, False, True, False],
            "const": [5.0, 5.0, 5.0, 1.0],  # constant on the training rows only
            "all_na": [np.nan] * 4,
            "one_and_na": [2.0, np.nan, 2.0, 2.0],  # R: unique() = 2, NA -> kept
            "count": [1, 2, 3, 4],
        }
    )
    train = np.array([True, True, True, False])
    kept, counts = candidate_columns(table, train)
    assert kept == ["num", "one_and_na", "count"]
    assert counts == {
        "columns": 7,
        "non_numeric": 2,
        "constant_on_training_rows": 2,
        "candidates": 3,
    }


def test_prediction_is_missing_where_a_model_term_is_missing() -> None:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"a": rng.normal(size=80), "b": rng.normal(size=80)})
    frame["y"] = (frame["a"] + rng.normal(size=80) > 0).astype(float)
    fit = fit_terms(frame, "y", ["a"])
    test = pd.DataFrame({"a": [0.0, np.nan, 1.0], "b": [np.nan, 1.0, 1.0]})
    probability = predict_probability(fit, test)
    assert np.isnan(probability.iloc[1]) and not np.isnan(probability.iloc[0])
    expected = 1 / (1 + np.exp(-(fit.coefficients[0] + fit.coefficients[1])))
    assert probability.iloc[2] == expected


def test_confusion_counts_strictly_above_the_threshold_on_scored_rows() -> None:
    y = pd.Series([1.0, 1.0, 0.0, 0.0, 0.0])
    p = pd.Series([0.42, 0.9, 0.43, 0.1, np.nan])
    assert confusion(y, p, 0.42) == {"tp": 1, "fp": 1, "tn": 1, "fn": 1}
    assert accuracy(confusion(y, p, 0.5)) == 0.75
    assert always_f_accuracy(y, p) == 0.5


def test_the_threshold_table_and_the_best_threshold_range() -> None:
    y = pd.Series([1.0, 0.0, 1.0, 0.0])
    p = pd.Series([0.8, 0.3, 0.45, 0.4])
    table = threshold_table(y, p)
    assert table["threshold"].tolist() == THRESHOLDS.tolist()
    assert 0.42 in table["threshold"].tolist()
    low, high, best = best_thresholds(y, p)
    assert (low, high, best) == (0.4, 0.449, 1.0)
