"""`fbgc ml` refuses private outputs and inputs in the wrong place (invented data only)."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from fbgc_ml.results.folder import RunResults, new_run, write_results
from fbgc_pipeline.cli import app

REPO = Path(__file__).resolve().parents[2]
PID = "P" + "001"
PASSWORD = "hunter2-secret"


def invoke(*args: str):
    return CliRunner().invoke(app, ["ml", *args])


def assert_quiet(result, id_secret: str) -> None:
    assert result.exit_code == 1, result.output
    for text in (id_secret, PID, PASSWORD):
        assert text not in result.output


def refused_outs(tmp_path: Path) -> list[Path]:
    return [REPO / "data" / "refused-out", tmp_path / "elsewhere"]


@pytest.mark.parametrize("where", ["repo", "elsewhere"])
def test_a_private_replication_writes_only_inside_the_private_zone(
    legacy_bundle, zone, tmp_path: Path, id_secret: str, where: str
) -> None:
    out = refused_outs(tmp_path)[where == "elsewhere"]
    args = ["replicate", "--source", "private", "--features", str(legacy_bundle.features)]
    args += ["--scales", str(legacy_bundle.scales), "--info", str(legacy_bundle.info)]
    result = invoke(*args, "--no-mlflow", "--out", str(out))
    assert_quiet(result, id_secret)
    assert "--out" in result.output and str(out) not in result.output
    assert not out.exists() and not (zone / "results").exists()


@pytest.mark.parametrize("where", ["repo", "elsewhere"])
def test_private_group_tests_write_only_inside_the_private_zone(
    zone, tmp_path: Path, id_secret: str, where: str
) -> None:
    out = refused_outs(tmp_path)[where == "elsewhere"]
    result = invoke("group-tests", "--source", "private", "--no-mlflow", "--out", str(out))
    assert_quiet(result, id_secret)
    assert "--out" in result.output and str(out) not in result.output
    assert not out.exists() and not (zone / "results").exists()


def test_private_group_tests_accept_an_out_inside_the_private_zone(zone) -> None:
    out = zone / "chosen"
    result = invoke(
        "group-tests", "--source", "private", "--no-mlflow", "--resamples", "5", "--out", str(out)
    )
    assert result.exit_code == 0, result.output
    assert len(list(out.glob("*/run.json"))) == 1


def test_a_private_replication_refuses_a_2019_input_inside_the_repo(
    legacy_bundle, zone, id_secret: str
) -> None:
    inside = REPO / "features-refused.RData"
    args = ["replicate", "--source", "private", "--no-mlflow", "--features", str(inside)]
    result = invoke(*args, "--scales", str(legacy_bundle.scales), "--info", str(legacy_bundle.info))
    assert_quiet(result, id_secret)
    assert "inside the repository" in result.output
    assert not (zone / "results").exists()


def private_results(folder: Path) -> Path:
    run = new_run(
        era="2026",
        kind="replication",
        model_type="stepwise_logit",
        source="private",
        params={},
        data_hash="d",
        seed=1,
        commit="abc",
    )
    write_results(folder, RunResults(run, {}))
    return folder


def test_a_private_publish_refuses_a_libpq_redirect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, id_secret: str
) -> None:
    source = private_results(tmp_path / "results")
    monkeypatch.setenv("PGHOSTADDR", "10.0.0.1")
    url = f"postgresql://someone:{PASSWORD}@localhost/fbgc"
    result = invoke("publish", "--from", str(source), "--db", url)
    assert_quiet(result, id_secret)
    assert "outside the repository" in result.output and "localhost" not in result.output


def test_a_private_publish_refuses_a_sqlite_file_inside_the_repo(
    tmp_path: Path, id_secret: str
) -> None:
    source = private_results(tmp_path / "results")
    database = REPO / "refused.sqlite"
    result = invoke("publish", "--from", str(source), "--db", f"sqlite:///{database.as_posix()}")
    assert_quiet(result, id_secret)
    assert not database.exists() and "refused.sqlite" not in result.output
