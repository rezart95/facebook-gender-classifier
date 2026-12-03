"""Live group test: the auto path, transforms and dropped rows, refusals, repeatability."""

import warnings

import numpy as np
import pandas as pd
import pytest

from fbgc_api.compute.group_test import group_test, transformed
from fbgc_api.compute.refusal import ComputeRefusalError
from fbgc_api.schemas.compute_results import GroupTestResult
from fbgc_ml.stats.group_tests import feature_row


def frame(m: list[float], f: list[float]) -> tuple[pd.Series, pd.Series]:
    values = pd.Series(m + f + [5.0], index=[f"S{i:03d}" for i in range(len(m) + len(f) + 1)])
    label = pd.Series([1.0] * len(m) + [0.0] * len(f) + [np.nan], index=values.index)
    return values, label


def normal_groups(seed: int = 3) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    return frame(list(rng.normal(1.0, 1.0, 40)), list(rng.normal(0.0, 1.0, 60)))


def assert_matches_stored(values: pd.Series, label: pd.Series, expected: str) -> None:
    out = group_test("msg_count", values, label, "none", "auto", 300)
    m = values[label == 1.0].to_numpy()
    f = values[label == 0.0].to_numpy()
    stored = feature_row("msg_count", m, f, 300)
    assert out["decision"]["chosen"] == stored["then_test"] == expected
    assert out["result"]["statistic"] == pytest.approx(stored["then_stat"], rel=1e-12)
    assert out["result"]["p_value"] == pytest.approx(stored["then_p"], rel=1e-12)
    assert out["effects"]["g_lo"] == stored["g_lo"]
    assert out["effects"]["rb_hi"] == stored["rb_hi"]
    assert out["p_mann_whitney"] == stored["p_mw"]
    assert out["n_m"] + out["n_f"] == len(m) + len(f)


def test_auto_matches_the_stored_rule_for_student() -> None:
    assert_matches_stored(*normal_groups(), "student")


def test_auto_matches_the_stored_rule_for_welch() -> None:
    rng = np.random.default_rng(4)
    assert_matches_stored(
        *frame(list(rng.normal(1.0, 1.0, 60)), list(rng.normal(0.0, 4.0, 60))), "welch"
    )


def test_auto_matches_the_stored_rule_for_mann_whitney() -> None:
    rng = np.random.default_rng(5)
    values, label = frame(list(rng.exponential(1.0, 40)), list(rng.exponential(2.0, 60)))
    assert_matches_stored(values, label, "mann_whitney")


def test_skewed_data_goes_to_mann_whitney() -> None:
    rng = np.random.default_rng(5)
    values, label = frame(list(rng.exponential(1.0, 40)), list(rng.exponential(2.0, 60)))
    out = group_test("msg_count", values, label, "none", "auto", 200)
    assert out["decision"] == {
        "normal_m": False,
        "normal_f": False,
        "equal_variances": None,
        "chosen": "mann_whitney",
    }
    assert out["result"]["df"] is None


def test_a_named_test_skips_the_decision() -> None:
    values, label = normal_groups()
    out = group_test("msg_count", values, label, "none", "welch", 200)
    assert out["decision"] is None
    assert out["result"]["test"] == "welch"
    assert out["result"]["df"] < 98


def test_log_and_sqrt_drop_rows_and_count_them() -> None:
    values, label = frame([0.0, 1.0, 2.0, 3.0, 4.0], [-1.0, 1.0, 2.0, 5.0, 6.0])
    assert group_test("k", values, label, "log", "auto", 200)["n_dropped"] == 2
    assert group_test("k", values, label, "sqrt", "auto", 200)["n_dropped"] == 1
    assert list(transformed(pd.Series([4.0, -1.0]), "sqrt")) == [2.0]


def test_too_few_values_or_a_constant_feature_is_not_testable() -> None:
    values, label = frame([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ComputeRefusalError) as caught:
        group_test("k", values, label, "none", "auto", 200)
    assert caught.value.code == "not_testable"
    assert caught.value.details == {"n_m": 2, "n_f": 3}
    values, label = frame([1.0] * 4, [1.0] * 4)
    with pytest.raises(ComputeRefusalError):
        group_test("k", values, label, "none", "auto", 200)


def test_both_groups_constant_is_not_testable_and_warns_nothing() -> None:
    values, label = frame([1.0] * 4, [2.0] * 4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ComputeRefusalError) as caught:
            group_test("k", values, label, "none", "auto", 200)
    assert caught.value.code == "not_testable"
    assert "and some variation" in caught.value.message


@pytest.mark.parametrize(
    ("m", "f", "constant", "variance_f"),
    [
        ([1.0] * 4, [1.0, 2.0, 3.0, 4.0], "shapiro_m", 0.0),
        ([1.0, 2.0, 5.0], [3.0] * 5, "shapiro_f", float("inf")),
    ],
)
def test_one_constant_group_is_tested_like_2a_and_warns_nothing(
    m: list[float], f: list[float], constant: str, variance_f: float
) -> None:
    values, label = frame(m, f)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = group_test("k", values, label, "none", "auto", 200)
        result = GroupTestResult.model_validate(out)
    assert out["decision"]["chosen"] == out["result"]["test"] == "mann_whitney"
    assert out["assumptions"][constant] is None
    assert out["assumptions"]["variance"]["f"] == variance_f
    assert out["assumptions"]["variance"]["p"] == 0.0
    assert result.assumptions.variance.f == (None if variance_f == float("inf") else 0.0)


def test_the_same_request_gives_the_same_interval() -> None:
    values, label = normal_groups(9)
    first = group_test("msg_count", values, label, "none", "auto", 500)
    again = group_test("msg_count", values, label, "none", "auto", 500)
    assert first == again
