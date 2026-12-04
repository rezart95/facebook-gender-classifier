"""MLflow tracking: a local SQLite store only, telemetry off, the results folder as artifacts."""

import os
import socket
from pathlib import Path

import pandas as pd
import pytest

from fbgc_ml.results.folder import RunResults, new_run, write_results
from fbgc_ml.tracking.mlflow_log import TrackingError, log_run, logged_metrics, quiet_mlflow

# MLflow's own SQLAlchemy models use the deprecated `noload` strategy; the repo's pytest config
# ignores that warning, but `pytest -W error` re-raises it inside mapper configuration (and the
# failed configuration then sticks for the process). Ignored only for the tests that open a store.
MLFLOW_NOLOAD = pytest.mark.filterwarnings(
    "ignore:The ``noload`` loader strategy is deprecated:sqlalchemy.exc.SADeprecationWarning"
)


def a_run() -> RunResults:
    run = new_run(
        era="2026",
        kind="group_tests",
        model_type="group_tests",
        source="synthetic",
        params={"bootstrap_seed": 2026, "long": "x" * 900},
        data_hash="d",
        seed=2026,
        commit="abc",
    )
    metrics = pd.DataFrame(
        {
            "metric": ["s1_1.student.t", "fold.metric", "nan.metric"],
            "repeat": [None, 0, None],
            "fold": [None, 3, None],
            "value": [-5.3, 0.7, float("nan")],
        }
    )
    return RunResults(run, {"metrics": metrics})


def test_telemetry_is_off_once_mlflow_is_imported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MLFLOW_DISABLE_TELEMETRY", raising=False)
    quiet_mlflow()
    from mlflow.telemetry import get_telemetry_client

    assert os.environ["MLFLOW_DISABLE_TELEMETRY"] == "true"
    assert get_telemetry_client() is None


def test_only_whole_run_metrics_with_finite_values_are_logged() -> None:
    assert logged_metrics(a_run()) == {"s1_1.student.t": -5.3}


@MLFLOW_NOLOAD
def test_a_run_is_logged_to_a_local_store(tmp_path: Path) -> None:
    results = a_run()
    folder = write_results(tmp_path / "results", results)
    store = tmp_path / "tracking" / "mlflow.db"
    run_id = log_run(results, folder, store)
    mlflow = quiet_mlflow()
    client = mlflow.MlflowClient(tracking_uri="sqlite:///" + store.as_posix())
    logged = client.get_run(run_id)
    assert logged.data.params["bootstrap_seed"] == "2026"
    assert len(logged.data.params["long"]) == 500
    assert logged.data.metrics == {"s1_1.student.t": -5.3}
    assert logged.data.tags["source"] == "synthetic"
    artifacts = {item.path for item in client.list_artifacts(run_id, "results")}
    assert artifacts == {"results/metrics.parquet", "results/run.json"}
    assert store.is_file() and (store.parent / "mlflow-artifacts").is_dir()


@MLFLOW_NOLOAD
def test_logging_a_run_opens_no_network_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[object] = []

    def refuse(*args: object, **kwargs: object) -> None:
        calls.append(args)
        raise OSError("no network in this test")

    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    results = a_run()
    folder = write_results(tmp_path / "results", results)
    log_run(results, folder, tmp_path / "tracking" / "mlflow.db")
    assert calls == []


def test_tracking_is_refused_while_telemetry_is_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")  # before mlflow's import builds a client
    import mlflow.telemetry

    monkeypatch.setattr(mlflow.telemetry, "get_telemetry_client", lambda: object())
    results = a_run()
    folder = write_results(tmp_path / "results", results)
    store = tmp_path / "tracking" / "mlflow.db"
    with pytest.raises(TrackingError, match="telemetry is still enabled"):
        log_run(results, folder, store)
    assert not store.exists()
