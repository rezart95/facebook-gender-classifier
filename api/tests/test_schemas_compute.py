"""Compute bodies: bounds, extra fields refused, thresholds rounded; NaN becomes null."""

import math

import pytest
from pydantic import ValidationError

from fbgc_api.schemas.compute import GroupTestRequest, LogitRequest, ThresholdRequest
from fbgc_api.schemas.compute_results import MetricSummary


def test_defaults_and_rounding() -> None:
    request = GroupTestRequest(feature="msg_count")
    assert (request.transform, request.test, request.resamples) == ("none", "auto", 2000)
    assert ThresholdRequest(run_id="r", threshold=0.4216).threshold == 0.422


@pytest.mark.parametrize(
    "body",
    [
        {"feature": "msg_count", "resamples": 100},
        {"feature": "Msg Count"},
        {"feature": "msg_count", "transform": "exp"},
        {"feature": "msg_count", "extra": 1},
    ],
)
def test_group_test_bounds(body: dict) -> None:
    with pytest.raises(ValidationError):
        GroupTestRequest.model_validate(body)


@pytest.mark.parametrize(
    "body",
    [
        {"features": []},
        {"features": [f"k{i}" for i in range(16)]},
        {"features": ["a", "a"]},
        {"features": ["a"], "cv_folds": 2},
        {"features": ["a"], "cv_folds": 11},
        {"features": ["a"], "rows": "test"},
    ],
)
def test_logit_bounds(body: dict) -> None:
    with pytest.raises(ValidationError):
        LogitRequest.model_validate(body)


def test_threshold_bounds() -> None:
    with pytest.raises(ValidationError):
        ThresholdRequest(run_id="r", threshold=1.5)


def test_nan_serialises_as_null() -> None:
    summary = MetricSummary(value=math.nan, mean=0.5, sd=None)
    assert summary.model_dump(mode="json") == {"value": None, "mean": 0.5, "sd": None}
