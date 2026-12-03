"""The three models: grids, prior shift, counted warnings, the stepwise adapter."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from fbgc_ml.models.gbm import GRID as GBM_GRID
from fbgc_ml.models.logit_enet import GRID as ENET_GRID
from fbgc_ml.models.logit_enet import build
from fbgc_ml.models.prior import prior_shift
from fbgc_ml.models.registry import model_spec
from fbgc_ml.models.spec import Params, fit_model
from fbgc_ml.models.stepwise_aic import StepwiseAic


def test_grids_are_ordered_simplest_first() -> None:
    assert len(ENET_GRID) == 14 and ENET_GRID[0] == {"C": 0.01, "l1_ratio": 1.0}
    assert ENET_GRID[-1] == {"C": 10.0, "l1_ratio": 0.5}
    assert len(GBM_GRID) == 8
    assert GBM_GRID[0] == {"num_leaves": 4, "min_child_samples": 20, "n_estimators": 100}


def test_the_profile_shortens_grids_and_step_candidates() -> None:
    assert len(model_spec("logit_enet", 2, None).grid) == 2
    assert len(model_spec("lightgbm", None, None).grid) == 8
    assert model_spec("stepwise_aic", 2, 40).grid == ({"max_columns": 40},)
    with pytest.raises(ValueError, match="unknown model"):
        model_spec("forest", None, None)


def test_balanced_models_predict_on_the_prevalence_scale(planted, small_logit) -> None:
    x, y = planted
    fitted = fit_model(small_logit, small_logit.grid[1], 1, x, y)
    raw = fitted.estimator.predict_proba(x)[:, 1]
    assert np.allclose(fitted.predict(x), prior_shift(raw, y.mean()))
    assert fitted.prevalence == pytest.approx(0.25)
    assert fitted.diagnostics["convergence_warnings"] == 0.0
    assert fitted.diagnostics["n_features"] == 7.0  # six columns and f_2's missing indicator


def one_iteration(params: Params, seed: int) -> Pipeline:
    return build(params, seed).set_params(logit__max_iter=1)


def test_a_convergence_warning_is_counted_not_hidden(planted, small_logit) -> None:
    x, y = planted
    stopped_early = replace(small_logit, build=one_iteration)
    fitted = fit_model(stopped_early, {"C": 10.0, "l1_ratio": 0.5}, 1, x, y)
    assert fitted.diagnostics["convergence_warnings"] == 1.0


def test_stepwise_imputes_selects_and_refits_its_terms(planted) -> None:
    x, y = planted
    model = StepwiseAic().fit(x, y)
    assert "f_0" in model.terms_ and "f_1" in model.terms_
    assert model.result_ is not None and model.result_.stopped != "rows_changed"
    probability = model.predict_proba(x)[:, 1]
    assert not np.isnan(probability).any()
    frozen = StepwiseAic(terms=model.terms_).fit(x, y)
    assert frozen.result_ is None
    assert np.allclose(frozen.predict_proba(x)[:, 1], probability)


def test_stepwise_keeps_at_most_max_columns_candidates(planted) -> None:
    x, y = planted
    model = StepwiseAic(max_columns=2).fit(x.assign(empty=np.nan), y)
    assert model.candidates_ == ["f_0", "f_1"]
    assert "empty" not in StepwiseAic().fit(x.assign(empty=np.nan), y).candidates_
    assert isinstance(model.predict_proba(pd.DataFrame(x)), np.ndarray)
