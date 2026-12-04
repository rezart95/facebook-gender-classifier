"""`fbgc ml` with MLflow tracking on: the run id lands in the folder and in the database."""

import json
import sys
from pathlib import Path

import pytest
import sqlalchemy as sa
from typer.testing import CliRunner

from fbgc_core.db.migrate import upgrade_to_head
from fbgc_pipeline.cli import app

# MLflow's own SQLAlchemy models use the deprecated `noload` strategy; the repo's pytest config
# ignores that warning, but `pytest -W error` re-raises it inside mapper configuration (and the
# failed configuration then sticks for the process). Ignored only for the tests that open a store.
MLFLOW_NOLOAD = pytest.mark.filterwarnings(
    "ignore:The ``noload`` loader strategy is deprecated:sqlalchemy.exc.SADeprecationWarning"
)


def invoke(*args: str):
    result = CliRunner().invoke(app, ["ml", *args])
    assert result.exit_code == 0, result.output
    return result


@MLFLOW_NOLOAD
def test_the_tracked_chain_records_the_mlflow_run_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = tmp_path / "mlflow" / "mlflow.db"
    for name in ("replicate", "analyses"):  # the package's `replicate` is the command function
        module = sys.modules[f"fbgc_ml.cli.{name}"]
        monkeypatch.setattr(module, "mlflow_store", lambda source: store)
    out = tmp_path / "results"
    replicate = json.loads(invoke("replicate", "--source", "synthetic", "--out", str(out)).stdout)
    invoke("group-tests", "--source", "synthetic", "--resamples", "5", "--out", str(out))
    assert store.exists()
    runs = [json.loads(p.read_text("utf-8")) for p in sorted(out.glob("*/run.json"))]
    assert len(runs) == 2 and all(run["mlflow_run_id"] for run in runs)
    url = f"sqlite:///{(tmp_path / 'fbgc.sqlite').as_posix()}"
    upgrade_to_head(url)
    loaded = CliRunner().invoke(app, ["load", "--synthetic", "--database-url", url])
    assert loaded.exit_code == 0, loaded.output
    invoke("publish", "--from", str(out), "--db", url)
    with sa.create_engine(url).connect() as connection:
        stored = connection.execute(
            sa.text("select mlflow_run_id from model_runs where run_id = :r"),
            {"r": replicate["run_id"]},
        ).scalar_one()
    assert stored
