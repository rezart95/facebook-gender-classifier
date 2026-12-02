"""Live logit: R's fit on complete rows, refusals, the separation flag, quick CV."""

import math

import numpy as np
import pandas as pd
import pytest

from fbgc_api.compute.cv import roc_auc, stratified_folds
from fbgc_api.compute.logit import logit_report
from fbgc_api.compute.refusal import ComputeRefusalError
from fbgc_ml.glm.frame import fit_terms
from fbgc_ml.glm.summary import coefficient_table


def planted(n: int = 200, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=n), rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(1.5 * a - 1.0)))).astype(float)
    frame = pd.DataFrame({"a": a, "b": b, "y": y})
    frame.loc[frame.index[:5], "b"] = np.nan
    frame.loc[frame.index[5:8], "y"] = np.nan
    return frame


def test_the_fit_is_the_r_port_on_complete_labelled_rows() -> None:
    """Parity with the ml port only: R parity itself is carried by the fbgc_ml glm tests."""
    frame = planted()
    out = logit_report(frame, ["a", "b"], 0)
    expected = coefficient_table(fit_terms(frame.dropna(), "y", ["a", "b"]))
    assert [row["term"] for row in out["coefficients"]] == ["(Intercept)", "a", "b"]
    estimates = [row["estimate"] for row in out["coefficients"]]
    np.testing.assert_allclose(estimates, expected["estimate"], rtol=0, atol=1e-12)
    assert out["n_used"] == 192 and out["n_dropped_missing"] == 5
    assert out["coefficients"][1]["odds_ratio"] == pytest.approx(np.exp(estimates[1]))
    assert out["converged"] and out["separation"]["flag"] is False
    assert out["cv"] is None


def test_too_few_rows_is_refused() -> None:
    frame = planted(40)
    frame.loc[frame.index[:20], "a"] = np.nan
    with pytest.raises(ComputeRefusalError) as caught:
        logit_report(frame, ["a"], 0)
    assert caught.value.code == "too_few_rows"


def test_a_separable_frame_raises_the_flag_with_the_r_warning() -> None:
    a = np.linspace(-3, 3, 60)
    frame = pd.DataFrame({"a": a, "y": (a > 0).astype(float)})
    out = logit_report(frame, ["a"], 0)
    assert out["separation"]["flag"] is True
    assert "glm.fit: fitted probabilities numerically 0 or 1 occurred" in out["warnings"]


def test_aliased_terms_are_listed() -> None:
    frame = planted().assign(c=lambda f: 2 * f["a"])
    out = logit_report(frame, ["a", "c"], 0)
    assert out["aliased"] == ["c"]
    assert math.isnan(out["coefficients"][2]["estimate"])


def test_folds_are_stratified_and_repeatable() -> None:
    y = np.array([1.0] * 20 + [0.0] * 80)
    folds = stratified_folds(y, 5)
    assert np.array_equal(folds, stratified_folds(y, 5))
    for fold in range(5):
        assert (y[folds == fold] == 1.0).sum() == 4
        assert (folds == fold).sum() == 20


def test_quick_cv_scores_every_row_and_beats_chance_on_a_planted_signal() -> None:
    out = logit_report(planted(), ["a", "b"], 5)
    cv = out["cv"]
    assert cv["n_scored"] == 192 and cv["folds_failed"] == 0 and cv["exploratory"] is True
    assert cv["roc_auc"] > 0.7
    assert 0.0 < cv["brier"] < 0.25


def test_roc_auc_counts_ties_half() -> None:
    y = np.array([1.0, 0.0, 1.0, 0.0])
    assert roc_auc(y, np.array([0.9, 0.1, 0.5, 0.5])) == 0.875
    assert math.isnan(roc_auc(np.array([1.0, 1.0]), np.array([0.2, 0.3])))
