"""Native SHAP: additivity, the linear formula, indicators folded back; importance rows."""

import numpy as np
import pytest

from fbgc_ml.explain.fold import FoldExplanation, explain_fold
from fbgc_ml.explain.importance import importance_table, selection_rows
from fbgc_ml.explain.shap_native import AdditivityError, check_additive, linear_contributions
from fbgc_ml.models.spec import fit_model
from fbgc_ml.models.stepwise_aic import stepwise_spec


def test_tree_shap_adds_up_to_the_margin(planted, small_gbm) -> None:
    x, y = planted
    fitted = fit_model(small_gbm, small_gbm.grid[0], 3, x, y)
    explanation = explain_fold(fitted, x.iloc[:40])
    assert explanation.shap is not None and explanation.shap.shape == (40, 6)
    assert explanation.coefficients is None


def test_linear_shap_is_beta_times_the_standardised_value(planted, small_logit) -> None:
    x, y = planted
    fitted = fit_model(small_logit, small_logit.grid[1], 3, x, y)
    pipeline = fitted.estimator
    phi = linear_contributions(pipeline, x)
    z = pipeline[:-1].transform(x)
    beta = pipeline[-1].coef_[0]
    names = list(pipeline[:-1].get_feature_names_out())
    f_2 = beta[names.index("f_2")] * z[:, names.index("f_2")]
    indicator = (
        beta[names.index("missingindicator_f_2")] * z[:, names.index("missingindicator_f_2")]
    )
    assert np.allclose(phi[:, 2], f_2 + indicator)
    assert np.allclose(phi[:, 0], beta[0] * z[:, 0])
    margin = pipeline.decision_function(x)
    assert np.allclose(phi.sum(axis=1) + pipeline[-1].intercept_[0], margin)


def test_a_broken_additivity_is_refused() -> None:
    with pytest.raises(AdditivityError):
        check_additive(np.ones((2, 2)), np.zeros(2), np.array([2.0, 3.0]))
    with pytest.raises(AdditivityError):  # a NaN gap is never "within tolerance"
        check_additive(np.ones((2, 2)), np.zeros(2), np.array([2.0, np.nan]))


def test_importance_rows_aggregate_over_fits() -> None:
    keys = ["a", "b"]
    fits = [
        FoldExplanation(
            shap=np.array([[1.0, 0.0], [-1.0, 0.0], [3.0, 0.0]]) * scale,
            values=np.array([[1.0, 5.0], [0.0, 5.0], [2.0, 5.0]]),
        )
        for scale in (1.0, 2.0)
    ]
    table = importance_table(fits, keys).set_index(["feature_key", "measure"])
    mean_abs = table.loc[("a", "shap_mean_abs")]
    assert mean_abs["value"] == pytest.approx(2.5)
    assert mean_abs["lo"] == pytest.approx(5 / 3 + 0.025 * 5 / 3)
    assert table.loc[("a", "shap_direction"), "value"] > 0.9  # larger values push towards M
    assert np.isnan(table.loc[("b", "shap_direction"), "value"])


def test_selection_rows_count_inclusions_and_signs() -> None:
    table = selection_rows([{"a": 1.0}, {"a": -2.0, "b": 0.5}, {}, {"a": 3.0}], ["a", "b", "c"])
    rows = table.set_index(["feature_key", "measure"])["value"]
    assert rows[("a", "step_freq")] == 0.75 and rows[("b", "step_freq")] == 0.25
    assert rows[("a", "step_positive_share")] == pytest.approx(2 / 3)
    assert np.isnan(rows[("c", "step_positive_share")])


def test_a_stepwise_fold_reports_its_selected_terms(planted) -> None:
    x, y = planted
    spec = stepwise_spec(None)
    explanation = explain_fold(fit_model(spec, spec.grid[0], 0, x, y), x)
    assert explanation.selected is not None and "f_0" in explanation.selected
    assert explanation.selected["f_0"] > 0 > explanation.selected["f_1"]
