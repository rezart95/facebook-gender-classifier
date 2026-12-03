"""The inner fits' counted diagnostics reach the fold rows as `inner.<key>`."""

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from fbgc_ml.cv.inner import inner_search
from fbgc_ml.cv.nested import OuterTask, nested_cv, outer_fold
from fbgc_ml.cv.splits import outer_folds
from fbgc_ml.models.logit_enet import build
from fbgc_ml.models.spec import Params
from fbgc_ml.models.stepwise_aic import stepwise_spec
from fbgc_ml.modern.fold_tables import fold_metric_rows, fold_values, out_of_fold

POINT = {"C": 1.0, "l1_ratio": 0.5}


def capped(params: Params, seed: int) -> Pipeline:
    """saga stopped after `max_iter` iterations (default 5000): a ConvergenceWarning per fit."""
    point = {k: v for k, v in params.items() if k != "max_iter"}
    return build(point, seed).set_params(logit__max_iter=params.get("max_iter", 5000))


def with_sparse(model: Any) -> Params:
    """The selected terms plus `sparse`, a column missing in every outer training row."""
    return {"terms": [*model.terms_, "sparse"]}


def fold_rows(folds, y: np.ndarray) -> pd.DataFrame:
    pids = pd.Index([f"S{i:03d}" for i in range(len(y))])
    return fold_metric_rows(folds, out_of_fold(folds, y, pids))


def test_inner_convergence_warnings_are_summed_onto_the_fold_rows(planted, small_logit) -> None:
    x, y = planted
    stopped = replace(small_logit, grid=({**POINT, "max_iter": 1},), build=capped)
    rows = fold_rows(nested_cv(stopped, x, y, [0], 3, 3, jobs=1), y)
    inner = rows[rows["metric"] == "inner.convergence_warnings"]
    assert len(inner) == 3 and (inner["value"] == 3.0).all()  # one warning per inner fit
    assert not rows["metric"].isin(["inner.terms_dropped", "inner.glm_not_converged"]).any()
    clean = fold_rows(nested_cv(small_logit, x, y, [0], 3, 3, jobs=1), y)
    assert (clean.loc[clean["metric"] == "inner.convergence_warnings", "value"] == 0.0).all()


def test_only_the_winning_grid_point_counts(planted, small_logit) -> None:
    x, y = planted
    spec = replace(small_logit, build=capped)
    folds = outer_folds(y, 0, 3)
    for grid in ((POINT, {**POINT, "max_iter": 1}), ({**POINT, "max_iter": 1}, POINT)):
        search = inner_search(spec, grid, x, y, folds, 1)
        assert search.params == POINT
        assert search.diagnostics == {"convergence_warnings": 0.0}


def test_a_frozen_term_missing_in_the_inner_training_rows_is_counted(planted) -> None:
    x, y = planted
    labels = outer_folds(y, 0, 3)
    sparse = x.assign(sparse=np.where(labels == 1, 1.0, np.nan))
    spec = replace(stepwise_spec(None), frozen=with_sparse)
    result = outer_fold(OuterTask(spec, sparse, y, 0, 1, labels, 3))
    assert result.inner_diagnostics == {
        "convergence_warnings": 0.0,
        "terms_dropped": 3.0,  # dropped in each of the 3 inner fits
        "glm_not_converged": 0.0,
    }
    assert "terms_dropped" not in result.diagnostics  # the selection fit drops nothing
    test = labels == 1
    rows = pd.DataFrame({"y": y[test], "probability": result.probability, "predicted": 0})
    values = fold_values(result, rows)
    assert values["inner.terms_dropped"] == 3.0 and values["inner.glm_not_converged"] == 0.0
