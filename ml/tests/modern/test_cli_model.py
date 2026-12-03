"""`fbgc ml model` and `fbgc ml stability` on the synthetic deck (smoke), then publish twice."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import sqlalchemy as sa
from typer.testing import CliRunner

from fbgc_core.db.migrate import upgrade_to_head
from fbgc_pipeline.cli import app

TABLES = ("model_runs", "predictions", "feature_importance", "calibration_bins", "model_metrics")


def invoke(*args: str):
    result = CliRunner().invoke(app, ["ml", *args])
    assert result.exit_code == 0, result.output
    return result


def payload(output: str) -> dict:
    return json.loads(output[output.index("{") :])


def counts(url: str) -> dict[str, int]:
    with sa.create_engine(url).connect() as connection:
        return {
            t: connection.execute(sa.text(f"select count(*) from {t}")).scalar_one() for t in TABLES
        }


def test_model_and_stability_publish_twice(tmp_path: Path) -> None:
    out = tmp_path / "results"
    common = ("--source", "synthetic", "--profile", "smoke", "--no-mlflow", "--out", str(out))
    model = invoke("model", *common, "--features", "nlp")
    assert "nlp: no features; part 1c is parked" in model.output
    model = invoke("model", *common, "--features", "survey", "--model", "all", "--jobs", "2")
    assert "population: 359 (76 M)" in model.output
    runs = payload(model.output)["runs"]
    assert len(runs) == 3 and all(r["run_id"].startswith("2026-nested_cv-synthetic-") for r in runs)
    stability = payload(invoke("stability", *common).output)
    assert stability["run_id"].startswith("2026-stability-synthetic-")
    assert stability["bootstrap.count"] == 2.0 and stability["glm_errors"] == 0.0
    url = f"sqlite:///{(tmp_path / 'fbgc.sqlite').as_posix()}"
    upgrade_to_head(url)
    loaded = CliRunner().invoke(app, ["load", "--synthetic", "--database-url", url])
    assert loaded.exit_code == 0, loaded.output
    invoke("publish", "--from", str(out), "--db", url)
    first = counts(url)
    invoke("publish", "--from", str(out), "--db", url)
    assert counts(url) == first
    assert first["model_runs"] == 4 and first["predictions"] == 3 * 359


def test_the_2019_stability_run_is_private_only() -> None:
    result = CliRunner().invoke(app, ["ml", "stability", "--source", "synthetic", "--era", "2019"])
    assert result.exit_code == 2 and "private only" in result.output


def test_the_2019_stability_run_needs_the_three_files(zone) -> None:
    result = CliRunner().invoke(app, ["ml", "stability", "--source", "private", "--era", "2019"])
    assert result.exit_code == 2 and "--features, --scales and --info" in result.output


def test_overall_leaves_out_a_nan_so_the_json_stays_valid() -> None:
    from fbgc_ml.cli.modern_common import overall  # after fbgc_pipeline.cli: import order
    from fbgc_ml.results.folder import RunResults

    rows = {"metric": ["roc_auc.mean", "roc_auc.sd"], "value": [0.7, np.nan]}
    frame = pd.DataFrame({**rows, "repeat": np.nan, "fold": np.nan})
    values = overall(RunResults({}, {"metrics": frame}), ("roc_auc.mean", "roc_auc.sd"))
    assert values == {"roc_auc.mean": 0.7}
    assert "NaN" not in json.dumps(values, allow_nan=False)


def test_a_private_2019_run_checks_the_private_zone_before_loading(tmp_path, monkeypatch) -> None:
    import importlib

    command = importlib.import_module("fbgc_ml.cli.stability")  # the module, not the command

    loaded: list[object] = []
    monkeypatch.setattr(command, "load_legacy_2019", lambda *paths: loaded.append(paths))
    monkeypatch.delenv("FBGC_PRIVATE_DIR", raising=False)
    files = [str(tmp_path / name) for name in ("features", "scales", "info")]
    flags = ("--features", files[0], "--scales", files[1], "--info", files[2])
    result = CliRunner().invoke(
        app, ["ml", "stability", "--source", "private", "--era", "2019", *flags]
    )
    assert result.exit_code != 0 and loaded == []
