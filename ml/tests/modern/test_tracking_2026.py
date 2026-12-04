"""MLflow for 2026 runs: model and feature-set tags; only overall metrics are logged."""

from pathlib import Path

import pandas as pd
import pytest

from fbgc_ml.results.folder import RunResults, new_run, write_results
from fbgc_ml.tracking.mlflow_log import log_run, logged_metrics, quiet_mlflow

# MLflow's own SQLAlchemy models use the deprecated `noload` strategy; the repo's pytest config
# ignores that warning, but `pytest -W error` re-raises it inside mapper configuration (and the
# failed configuration then sticks for the process). Ignored only for the tests that open a store.
MLFLOW_NOLOAD = pytest.mark.filterwarnings(
    "ignore:The ``noload`` loader strategy is deprecated:sqlalchemy.exc.SADeprecationWarning"
)


def a_nested_run() -> RunResults:
    run = new_run(
        era="2026",
        kind="nested_cv",
        model_type="lightgbm",
        source="synthetic",
        params={"feature_set": "survey", "profile": "smoke"},
        data_hash="d",
        seed=2026,
        commit="c",
    )
    metrics = pd.DataFrame(
        {
            "metric": ["roc_auc.mean", "roc_auc", "roc_auc"],
            "repeat": [None, 0, 0],
            "fold": [None, None, 2],
            "value": [0.61, 0.6, 0.7],
        }
    )
    return RunResults(run, {"metrics": metrics})


def test_rows_with_a_repeat_or_a_fold_stay_in_the_folder() -> None:
    assert logged_metrics(a_nested_run()) == {"roc_auc.mean": 0.61}


@MLFLOW_NOLOAD
def test_a_nested_run_is_tagged_with_its_model_and_feature_set(tmp_path: Path) -> None:
    results = a_nested_run()
    folder = write_results(tmp_path / "results", results)
    store = tmp_path / "tracking" / "mlflow.db"
    run_id = log_run(results, folder, store)
    client = quiet_mlflow().MlflowClient(tracking_uri="sqlite:///" + store.as_posix())
    tags = client.get_run(run_id).data.tags
    assert tags["kind"] == "nested_cv" and tags["model_type"] == "lightgbm"
    assert tags["feature_set"] == "survey"
