"""One nested_cv results record: its tables, their keys, and a valid results folder."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fbgc_core.catalogue import default_catalogue
from fbgc_ml.modern.feature_sets import FeatureSet
from fbgc_ml.modern.nested_run import nested_run
from fbgc_ml.modern.population import Population
from fbgc_ml.modern.profiles import Profile
from fbgc_ml.results.folder import read_results, write_results

TINY = Profile("smoke", 2, 3, 3, 2, 3, 2, 4)


@pytest.fixture
def population(planted) -> Population:
    x, y = planted
    x = x.set_axis([f"S{i:03d}" for i in range(1, len(x) + 1)])
    return Population(x, y, 5, "synthetic", default_catalogue())


def overall(results) -> pd.Series:
    metrics = results.tables["metrics"]
    rows = metrics[metrics["repeat"].isna() & metrics["fold"].isna()]
    return rows.set_index("metric")["value"]


def test_a_logit_run_on_the_all_set_has_every_table(population, tmp_path: Path) -> None:
    keys = list(population.features.columns)
    results = nested_run(population, FeatureSet("all", keys, ["toy"]), "logit_enet", TINY, 1, "c")
    assert results.run_id.startswith("2026-nested_cv-synthetic-")
    assert set(results.tables) == {
        "metrics",
        "predictions",
        "thresholds",
        "calibration",
        "importance",
        "coefficients",
        "permutation",
    }
    predictions = results.tables["predictions"]
    assert len(predictions) == 2 * len(population.y)
    assert not predictions.duplicated(["pid", "repeat"]).any()
    assert predictions["fold"].notna().all()
    assert (results.tables["thresholds"][["tp", "fp", "tn", "fn"]].sum(axis=1) == 320).all()
    assert results.tables["calibration"]["n"].sum() == 320
    assert len(results.tables["permutation"]) == 6
    values = overall(results)
    for name in ("roc_auc.mean", "roc_auc.sd", "calibration.slope.mean", "baseline.pr_auc"):
        assert name in values.index
    assert values["population.excluded"] == 5.0 and values["permutation.count"] == 3.0
    folder = write_results(tmp_path, results)
    assert read_results(folder).run["params"]["scikit_learn"] == "1.9.1"


def test_per_fold_and_per_repeat_rows_are_keyed(population) -> None:
    keys = list(population.features.columns)
    results = nested_run(population, FeatureSet("survey", keys, ["toy"]), "lightgbm", TINY, 1, "c")
    metrics = results.tables["metrics"]
    fold_rows = metrics[metrics["fold"].notna()]
    assert set(fold_rows["repeat"]) == {0, 1} and set(fold_rows["fold"]) == {0, 1, 2}
    assert {"threshold", "param.num_leaves", "inner_log_loss"} <= set(fold_rows["metric"])
    repeat_rows = metrics[metrics["repeat"].notna() & metrics["fold"].isna()]
    assert set(repeat_rows["metric"]) >= {"roc_auc", "calibration.intercept"}
    assert "permutation" not in results.tables and "coefficients" not in results.tables
    importance = results.tables["importance"]
    assert set(importance["measure"]) == {"shap_mean_abs", "shap_direction"}
    top = importance[importance["measure"] == "shap_mean_abs"].nlargest(2, "value")
    assert set(top["feature_key"]) == {"f_0", "f_1"}


def test_the_stepwise_run_stores_its_final_terms(population) -> None:
    keys = list(population.features.columns)
    results = nested_run(population, FeatureSet("all", keys, ["toy"]), "stepwise_aic", TINY, 1, "c")
    coefficients = results.tables["coefficients"]
    assert coefficients["feature_key"].iloc[0] == "(Intercept)"
    assert {"f_0", "f_1"} <= set(coefficients["feature_key"])
    assert "permutation" not in results.tables
    assert set(results.tables["importance"]["measure"]) == {"step_freq", "step_positive_share"}
    assert np.isfinite(overall(results)["final.terms"])
