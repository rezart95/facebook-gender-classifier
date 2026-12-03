"""Live logit failure paths: refused inputs, fit errors, non-convergence, failed CV folds."""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from fbgc_api.compute import cv, logit
from fbgc_api.compute.logit import logit_report
from fbgc_api.compute.refusal import ComputeRefusalError
from fbgc_ml.glm.fit import GlmError
from fbgc_ml.glm.frame import fit_terms


def labelled(n_m: int, n_f: int, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(n_m), np.zeros(n_f)]
    return pd.DataFrame({"a": rng.normal(size=len(y)) + y, "b": rng.normal(size=len(y)), "y": y})


def refusal(frame: pd.DataFrame, features: list[str], folds: int = 0) -> ComputeRefusalError:
    with pytest.raises(ComputeRefusalError) as caught:
        logit_report(frame, features, folds)
    return caught.value


@pytest.mark.parametrize("features", [["a", "a"], ["a", "b", "a"], ["y"], ["a", "y"]])
def test_repeated_or_response_named_features_are_refused_as_bad_features(
    features: list[str],
) -> None:
    error = refusal(labelled(30, 30).assign(c=1.0), features, 5)
    assert error.code == "bad_features"
    assert error.details == {
        "repeated": sorted({f for f in features if features.count(f) > 1}),
        "reserved": "y" in features,
    }


@pytest.mark.parametrize(
    "raised", [np.linalg.LinAlgError("SVD did not converge"), ValueError("bad"), GlmError("stop")]
)
def test_a_fit_error_is_refused_as_fit_failed(
    monkeypatch: pytest.MonkeyPatch, raised: Exception
) -> None:
    def boom(*_: Any) -> None:
        raise raised

    monkeypatch.setattr(logit, "fit_terms", boom)
    error = refusal(labelled(30, 30), ["a"])
    assert error.code == "fit_failed" and error.message == str(raised)


@pytest.mark.parametrize(
    ("n_m", "n_f", "expected"),
    [(9, 51, {"n_used": 60, "n_m": 9, "n_f": 51}), (12, 13, {"n_used": 25, "n_m": 12, "n_f": 13})],
)
def test_too_few_rows_names_the_limits_and_counts(
    n_m: int, n_f: int, expected: dict[str, int]
) -> None:
    error = refusal(labelled(n_m, n_f), ["a"])
    assert error.code == "too_few_rows" and error.details == expected
    assert "30 complete rows" in error.message and "10 per class" in error.message


def test_the_limits_are_inclusive() -> None:
    assert logit_report(labelled(10, 20), ["a"], 0)["n_used"] == 30


def test_a_non_converged_perfect_separation_is_reported_not_refused() -> None:
    a = np.linspace(-3, 3, 60)
    out = logit_report(pd.DataFrame({"a": a, "y": (a > 0).astype(float)}), ["a"], 0)
    assert out["converged"] is False and out["iterations"] == 25
    assert "glm.fit: algorithm did not converge" in out["warnings"]
    assert out["separation"]["flag"] is True


def test_quasi_separation_converges_yet_raises_the_flag() -> None:
    a = np.r_[np.linspace(-3, -0.1, 25), np.zeros(10), np.linspace(0.1, 3, 25)]
    y = np.r_[np.zeros(25), [0.0, 1.0] * 5, np.ones(25)]
    out = logit_report(pd.DataFrame({"a": a, "y": y}), ["a"], 0)
    assert out["converged"] is True
    assert out["separation"]["flag"] is True
    assert 0 < out["separation"]["share_fitted_at_0_or_1"] < 1
    assert "glm.fit: fitted probabilities numerically 0 or 1 occurred" in out["warnings"]


def test_failed_folds_are_counted_and_left_unscored(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = iter(range(100))

    def flaky(frame: pd.DataFrame, response: str, features: Any) -> Any:
        if next(calls) in (1, 3):
            raise np.linalg.LinAlgError("singular")
        return fit_terms(frame, response, features)

    monkeypatch.setattr(cv, "fit_terms", flaky)
    frame = labelled(30, 70)
    out = cv.quick_cv(frame, ["a", "b"], 5)
    assert out["folds_failed"] == 2 and out["folds"] == 5
    assert out["n_scored"] == 60 and 0.0 <= out["roc_auc"] <= 1.0


def test_when_every_fold_fails_the_scores_are_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_: Any) -> None:
        raise GlmError("stop")

    monkeypatch.setattr(cv, "fit_terms", boom)
    out = cv.quick_cv(labelled(20, 40), ["a"], 3)
    assert out["folds_failed"] == 3 and out["n_scored"] == 0
    assert all(np.isnan(out[name]) for name in cv.SCORES)
