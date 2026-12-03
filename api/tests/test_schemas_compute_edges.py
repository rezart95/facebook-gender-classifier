"""Compute schemas: exact bounds (the failing field is named), undefined numbers become null."""

import inspect
import math

import pytest
from pydantic import ValidationError

from fbgc_api.schemas import compute_results
from fbgc_api.schemas.compute import LogitRequest, ThresholdRequest
from fbgc_api.schemas.compute_results import (
    Assumptions,
    Decision,
    GroupTestOutcome,
    LogitResult,
    MetricSummary,
    Separation,
    Shapiro,
    VarianceTest,
)


def failing_fields(model: type, body: dict) -> set[str]:
    with pytest.raises(ValidationError) as caught:
        model.model_validate(body)
    return {str(error["loc"][0]) for error in caught.value.errors()}


def test_no_public_result_class_is_named_like_a_test() -> None:
    names = [n for n, _ in inspect.getmembers(compute_results, inspect.isclass)]
    assert not [name for name in names if name.startswith("Test")]
    assert GroupTestOutcome(test="welch", statistic=1.0, p_value=0.5, df=3.0).test == "welch"


@pytest.mark.parametrize("count", [1, 15])
def test_features_count_inside_the_bounds(count: int) -> None:
    assert len(LogitRequest(features=[f"k{i}" for i in range(count)]).features) == count


def test_sixteen_features_are_refused() -> None:
    assert failing_fields(LogitRequest, {"features": [f"k{i}" for i in range(16)]}) == {"features"}


@pytest.mark.parametrize("folds", [0, 3, 10])
def test_cv_folds_accepted(folds: int) -> None:
    assert LogitRequest(features=["a"], cv_folds=folds).cv_folds == folds


@pytest.mark.parametrize("folds", [1, 2, 11, -1])
def test_cv_folds_refused(folds: int) -> None:
    assert failing_fields(LogitRequest, {"features": ["a"], "cv_folds": folds}) == {"cv_folds"}


@pytest.mark.parametrize("threshold", [0, 1, 0.0004])
def test_threshold_edges_accepted(threshold: float) -> None:
    assert 0.0 <= ThresholdRequest(run_id="r", threshold=threshold).threshold <= 1.0


@pytest.mark.parametrize("threshold", [-0.001, 1.001])
def test_threshold_outside_the_unit_interval_is_refused(threshold: float) -> None:
    assert failing_fields(ThresholdRequest, {"run_id": "r", "threshold": threshold}) == {
        "threshold"
    }


@pytest.mark.parametrize("key", ["Bad Key", "1abc", "", "a" * 65, "a-b"])
def test_logit_feature_items_use_the_feature_key_pattern(key: str) -> None:
    assert failing_fields(LogitRequest, {"features": ["ok", key]}) == {"features"}


def test_undefined_numbers_serialise_as_null() -> None:
    bad = (math.nan, math.inf, -math.inf)
    assert Shapiro(w=bad[0], p=bad[1]).model_dump() == {"w": None, "p": None}
    variance = VarianceTest(f=bad[2], df1=bad[0], df2=bad[1], p=bad[0])
    assert variance.model_dump() == {"f": None, "df1": None, "df2": None, "p": None}
    assert MetricSummary(value=bad[1], mean=bad[2], sd=bad[0]).model_dump() == {
        "value": None,
        "mean": None,
        "sd": None,
    }
    separation = Separation(flag=True, max_abs_estimate_over_se=bad[1], share_fitted_at_0_or_1=0.5)
    logit = LogitResult(
        features=["a"],
        rows="all",
        n_used=40,
        n_dropped_missing=0,
        coefficients=[],
        aliased=[],
        deviance=bad[1],
        null_deviance=bad[0],
        aic=bad[2],
        iterations=3,
        converged=False,
        warnings=[],
        separation=separation,
        cv=None,
    )
    dumped = logit.model_dump(mode="json")
    assert (dumped["deviance"], dumped["null_deviance"], dumped["aic"]) == (None, None, None)
    assert dumped["separation"]["max_abs_estimate_over_se"] is None
    assert Assumptions(shapiro_m=None, shapiro_f=None, variance=variance).shapiro_m is None
    assert Decision(normal_m=True, normal_f=True, equal_variances=None, chosen="welch").chosen
