"""`fbgc ml` on synthetic data: split-2019, replicate, group-tests, then publish twice."""

import json
from pathlib import Path

import sqlalchemy as sa
from typer.testing import CliRunner

from fbgc_core.db.migrate import upgrade_to_head
from fbgc_pipeline.cli import app

RESULT_TABLES = (
    "model_runs",
    "model_metrics",
    "stepwise_trace",
    "predictions",
    "group_tests",
    "scale_correlations",
    "model_thresholds",
    "model_coefficients",
)


def invoke(*args: str):
    result = CliRunner().invoke(app, ["ml", *args])
    assert result.exit_code == 0, result.output
    return result


def counts(url: str) -> dict[str, int]:
    with sa.create_engine(url).connect() as connection:
        return {
            t: connection.execute(sa.text(f"select count(*) from {t}")).scalar_one()
            for t in RESULT_TABLES
        }


def test_split_2019_prints_both_kinds() -> None:
    payload = json.loads(invoke("split-2019").output)
    assert payload["rejection"][:3] == [11, 308, 95]
    assert payload["rounding"][:3] == [230, 142, 65]
    assert len(payload["rejection"]) == len(payload["rounding"]) == 70


def test_the_synthetic_chain_publishes_twice_with_the_same_rows(tmp_path: Path) -> None:
    out = tmp_path / "results"
    replicate = json.loads(
        invoke("replicate", "--source", "synthetic", "--no-mlflow", "--out", str(out)).output
    )
    assert replicate["run_id"].startswith("2026-replication-synthetic-")
    groups = json.loads(
        invoke(
            "group-tests",
            "--source",
            "synthetic",
            "--no-mlflow",
            "--resamples",
            "20",
            "--out",
            str(out),
        ).output
    )
    assert groups["features"] == 577
    url = f"sqlite:///{(tmp_path / 'fbgc.sqlite').as_posix()}"
    upgrade_to_head(url)
    loaded = CliRunner().invoke(app, ["load", "--synthetic", "--database-url", url])
    assert loaded.exit_code == 0, loaded.output
    invoke("publish", "--from", str(out), "--db", url)
    first = counts(url)
    invoke("publish", "--from", str(out), "--db", url)
    assert counts(url) == first
    assert first["model_runs"] == 2 and first["group_tests"] == 577
    with sa.create_engine(url).connect() as connection:
        split = connection.execute(
            sa.text("select count(*) from participants where split_2019 = 'test'")
        ).scalar_one()
    assert split == 70


def test_publish_refuses_a_bad_url_and_an_empty_folder(tmp_path: Path) -> None:
    bad = CliRunner().invoke(app, ["ml", "publish", "--from", str(tmp_path), "--db", "nope"])
    assert bad.exit_code == 1 and "not valid" in bad.output
    url = f"sqlite:///{(tmp_path / 'x.sqlite').as_posix()}"
    empty = CliRunner().invoke(app, ["ml", "publish", "--from", str(tmp_path), "--db", url])
    assert empty.exit_code == 1 and "no results folder" in empty.output


def test_the_private_replication_needs_the_three_2019_files() -> None:
    result = CliRunner().invoke(app, ["ml", "replicate", "--source", "private"])
    assert result.exit_code == 2 and "--features, --scales and --info" in result.output
