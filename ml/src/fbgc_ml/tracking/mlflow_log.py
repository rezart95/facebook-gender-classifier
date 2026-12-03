"""Track a run in a local MLflow store: parameters, metrics and the results folder as artifacts.

- The store is SQLite only (FBGC_PRIVATE_DIR/mlflow.db for private runs, the gitignored
  .mlflow/mlflow.db in the repo for synthetic runs); no remote tracking URI is ever used.
- Usage telemetry is switched off before MLflow is imported: MLFLOW_DISABLE_TELEMETRY=true is
  the switch mlflow 3.18.0 reads in `mlflow.telemetry.utils.is_telemetry_disabled`
  (DO_NOT_TRACK is honoured only as "true"), and `get_telemetry_client()` must then be None.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from types import ModuleType
from typing import cast

import pandas as pd

from fbgc_ml.results.folder import RunResults

QUIET_ENVIRONMENT = {
    "MLFLOW_DISABLE_TELEMETRY": "true",
    "DO_NOT_TRACK": "true",
    "MLFLOW_DISABLE_AGENT_HINT": "1",
}
EXPERIMENT = "fbgc"
MAX_PARAM = 500  # MLflow's limit on a parameter value


class TrackingError(RuntimeError):
    """MLflow could not be used safely (telemetry on, or not a local store)."""


def quiet_mlflow() -> ModuleType:
    """Import MLflow with telemetry off, and prove it is off."""
    os.environ.update(QUIET_ENVIRONMENT)
    try:
        import mlflow
        from mlflow.telemetry import get_telemetry_client
    except ImportError:
        raise TrackingError(
            "MLflow is not installed: install fbgc-ml[tracking] (uv sync --all-packages) "
            "or pass --no-mlflow"
        ) from None

    if get_telemetry_client() is not None:
        raise TrackingError("MLflow telemetry is still enabled; refusing to track")
    return mlflow


def tracking_uri(store: Path) -> str:
    return "sqlite:///" + store.resolve().as_posix()


def flat_params(params: dict[str, object]) -> dict[str, str]:
    return {key: str(value)[:MAX_PARAM] for key, value in sorted(params.items())}


def logged_metrics(results: RunResults) -> dict[str, float]:
    frame = results.tables.get("metrics")
    if frame is None:
        return {}
    rows = zip(frame["metric"], frame["repeat"], frame["fold"], frame["value"], strict=True)
    return {
        str(name): float(value)
        for name, repeat, fold, value in rows
        if pd.isna(repeat) and pd.isna(fold) and math.isfinite(value)  # overall rows only
    }


def log_run(results: RunResults, folder: Path, store: Path) -> str:
    """Log one written results folder; returns the MLflow run id."""
    mlflow = quiet_mlflow()
    store.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri(store))
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    experiment_id = (
        experiment.experiment_id
        if experiment is not None
        else mlflow.create_experiment(
            EXPERIMENT, artifact_location=(store.parent / "mlflow-artifacts").resolve().as_uri()
        )
    )
    params = cast(dict[str, object], results.run["params"])
    tags = {
        "era": str(results.run["era"]),
        "kind": str(results.run["kind"]),
        "source": str(results.run["source"]),
        "model_type": str(results.run["model_type"]),
        "feature_set": str(params.get("feature_set", "")),
    }
    with mlflow.start_run(experiment_id=experiment_id, run_name=results.run_id, tags=tags) as run:
        mlflow.log_params(flat_params(params))
        metrics = logged_metrics(results)
        if metrics:
            mlflow.log_metrics(metrics)
        mlflow.log_artifacts(str(folder), artifact_path="results")
    return str(run.info.run_id)
