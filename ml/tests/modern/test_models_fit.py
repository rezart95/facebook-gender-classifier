"""fit_model for each model: LightGBM wiring, determinism, the stepwise adapter, frozen terms."""

import numpy as np
import pytest

from fbgc_ml.models.logit_enet import LOGIT_ENET
from fbgc_ml.models.prior import prior_shift
from fbgc_ml.models.registry import model_spec
from fbgc_ml.models.spec import fit_model
from fbgc_ml.models.stepwise_aic import StepwiseAic, stepwise_spec


def test_lightgbm_is_prior_shifted_and_reports_its_diagnostics(planted, small_gbm) -> None:
    x, y = planted
    fitted = fit_model(small_gbm, small_gbm.grid[0], 1, x, y)
    raw = fitted.estimator.predict_proba(x)[:, 1]
    assert np.allclose(fitted.predict(x), prior_shift(raw, y.mean()))
    assert not np.allclose(fitted.predict(x), raw)
    assert fitted.prevalence == pytest.approx(0.25)
    assert fitted.diagnostics["convergence_warnings"] == 0.0
    assert fitted.diagnostics["n_features"] == 6.0
    assert 2.0 <= fitted.diagnostics["features_used"] <= 6.0
    assert not small_gbm.selects


def test_the_same_seed_gives_the_same_predictions(planted, small_logit, small_gbm) -> None:
    x, y = planted
    for spec in (small_logit, small_gbm):
        one = fit_model(spec, spec.grid[1], 7, x, y).predict(x)
        two = fit_model(spec, spec.grid[1], 7, x, y).predict(x)
        assert np.array_equal(one, two)
    other = fit_model(small_gbm, small_gbm.grid[1], 8, x, y).predict(x)
    assert not np.array_equal(other, fit_model(small_gbm, small_gbm.grid[1], 7, x, y).predict(x))


def test_a_stepwise_fit_is_not_prior_shifted(planted) -> None:
    x, y = planted
    spec = stepwise_spec(None)
    fitted = fit_model(spec, spec.grid[0], 1, x, y)
    assert np.array_equal(fitted.predict(x), fitted.estimator.predict_proba(x)[:, 1])
    assert fitted.diagnostics["terms"] >= 2.0 and fitted.diagnostics["terms_dropped"] == 0.0
    assert fitted.diagnostics["convergence_warnings"] == 0.0


def test_a_selecting_spec_freezes_its_terms_through_fit_model(planted, small_logit) -> None:
    x, y = planted
    spec = stepwise_spec(None)
    assert spec.selects and not small_logit.selects and not LOGIT_ENET.selects
    selected = fit_model(spec, spec.grid[0], 1, x, y)
    terms = spec.frozen(selected.estimator)
    assert terms == {"terms": selected.estimator.terms_}
    refit = fit_model(spec, terms, 1, x, y)
    assert refit.estimator.result_ is None
    assert np.allclose(refit.predict(x), selected.predict(x))


@pytest.mark.filterwarnings("error")
def test_a_frozen_term_missing_everywhere_is_dropped_and_counted(planted) -> None:
    x, y = planted
    spec = stepwise_spec(None)
    fitted = fit_model(spec, {"terms": ["f_0", "empty", "f_1"]}, 1, x.assign(empty=np.nan), y)
    assert fitted.estimator.terms_ == ["f_0", "f_1"]
    assert fitted.diagnostics["terms_dropped"] == 1.0
    assert np.isfinite(fitted.predict(x.assign(empty=np.nan))).all()
    assert StepwiseAic(terms=["empty"]).fit(x.assign(empty=np.nan), y).terms_ == []


def test_zero_is_a_cap_not_no_cap(planted) -> None:
    x, y = planted
    assert model_spec("logit_enet", 0, None).grid == ()
    assert model_spec("lightgbm", 0, None).grid == ()
    assert model_spec("stepwise_aic", None, 0).grid == ({"max_columns": 0},)
    assert StepwiseAic(max_columns=0).fit(x, y).candidates_ == []
