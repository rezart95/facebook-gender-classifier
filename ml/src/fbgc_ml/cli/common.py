"""Where `fbgc ml` reads and writes, and how a finished run is stored and tracked.

Synthetic runs: inputs data/synthetic, results data/results (committed), MLflow .mlflow/.
Private runs: results FBGC_PRIVATE_DIR/results, MLflow FBGC_PRIVATE_DIR/mlflow.db.
"""

from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path

import typer

from fbgc_core.settings import is_inside
from fbgc_ml.results.folder import RunResults, git_commit, write_results
from fbgc_ml.tracking.mlflow_log import TrackingError, log_run, quiet_mlflow
from fbgc_pipeline.cli.common import private_zone, repo_root

RESULTS_DIR = "results"
MLFLOW_STORE = "mlflow.db"


class Source(StrEnum):
    SYNTHETIC = "synthetic"
    PRIVATE = "private"


def synthetic_dir() -> Path:
    return repo_root() / "data" / "synthetic"


def ensure_private_out(source: Source, given: Path | None) -> None:
    """Outputs keyed by real people are written only under FBGC_PRIVATE_DIR (check this first)."""
    if source is not Source.PRIVATE or given is None:
        return
    if not is_inside(given, private_zone().private_dir):
        typer.echo("refusing --out: a private run writes only inside FBGC_PRIVATE_DIR")
        raise typer.Exit(1)


def results_root(source: Source, given: Path | None) -> Path:
    if given is not None:
        return given
    if source is Source.SYNTHETIC:
        return repo_root() / "data" / RESULTS_DIR
    return private_zone().private_dir / RESULTS_DIR


def mlflow_store(source: Source) -> Path:
    if source is Source.SYNTHETIC:
        return repo_root() / ".mlflow" / MLFLOW_STORE
    return private_zone().private_dir / MLFLOW_STORE


def ensure_tracking(enabled: bool) -> None:
    """With tracking on, check MLflow can be imported quietly before any work is done."""
    if not enabled:
        return
    try:
        quiet_mlflow()
    except TrackingError as error:
        typer.echo(str(error))
        raise typer.Exit(1) from None


def commit() -> str:
    return git_commit(repo_root())


def finish(results: RunResults, root: Path, store: Path | None) -> Path:
    """Write the results folder; with a store, track it and record the MLflow run id."""
    folder = write_results(root, results)
    if store is not None:
        results.run["mlflow_run_id"] = log_run(results, folder, store)
        folder = write_results(root, results)
    return folder


def echo_json(payload: object) -> None:
    typer.echo(json.dumps(payload, indent=2, default=str))
