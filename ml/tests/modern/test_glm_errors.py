"""A glm error in one bootstrap resample is recorded and counted; in a fold it names the fold."""

from dataclasses import replace

import numpy as np
import pytest

from fbgc_ml.cv.nested import FoldError, nested_cv
from fbgc_ml.glm.fit import GlmError
from fbgc_ml.models.stepwise_aic import StepwiseAic
from fbgc_ml.stability import bootstrap
from fbgc_ml.stability.bootstrap import Selection, bootstrap_selections
from fbgc_ml.stability.frequencies import frequency_table, stability_metrics


def failing_on(calls: dict[int, Exception]) -> type[StepwiseAic]:
    """A StepwiseAic whose n-th fit (from 1, in task order) raises the given error."""
    seen = [0]

    class Failing(StepwiseAic):
        def fit(self, x, y):
            seen[0] += 1
            if seen[0] in calls:
                raise calls[seen[0]]
            return super().fit(x, y)

    return Failing


def test_a_resample_whose_glm_fails_is_recorded_and_counted(planted, monkeypatch) -> None:
    x, y = planted
    errors = {2: GlmError("no valid set of coefficients"), 4: np.linalg.LinAlgError("singular")}
    monkeypatch.setattr(bootstrap, "StepwiseAic", failing_on(errors))
    full, selections = bootstrap_selections(x, y, 3, None, jobs=1)
    assert [s.stopped for s in selections][0::2] == ["glm_error", "glm_error"]
    assert selections[0].terms == {} and selections[1].stopped != "glm_error"
    metrics = stability_metrics(full, selections, {"thesis.a": "f_0"})
    assert metrics["glm_errors"] == 2.0 and metrics["stop.glm_error"] == 2.0
    assert metrics["bootstrap.count"] == 3.0
    assert metrics["size.mean"] == len(selections[1].terms)  # over the finished resample only
    assert metrics["thesis_term.thesis.a"] == 1.0
    table = frequency_table(selections, ["f_0"]).set_index("measure")["value"]
    assert table["step_freq"] == 1.0


def test_a_failing_full_data_selection_is_an_error(planted, monkeypatch) -> None:
    x, y = planted
    monkeypatch.setattr(bootstrap, "StepwiseAic", failing_on({1: GlmError("rank")}))
    with pytest.raises(RuntimeError, match="full-data selection: GlmError: rank"):
        bootstrap_selections(x, y, 2, None, jobs=1)


def test_no_glm_error_counts_zero() -> None:
    full = Selection({"a": 1.0}, "best", 2)
    assert stability_metrics(full, [full], {})["glm_errors"] == 0.0


class Singular:
    def fit(self, x, y):
        raise np.linalg.LinAlgError("Singular matrix")


def test_a_glm_error_in_a_fold_names_the_repeat_and_the_fold(planted, small_logit) -> None:
    x, y = planted
    broken = replace(small_logit, build=lambda params, seed: Singular())
    message = "logit_enet: repeat 1, outer fold 0: LinAlgError: Singular matrix"
    with pytest.raises(FoldError, match=message):
        nested_cv(broken, x, y, [1], 3, 3, jobs=1)
