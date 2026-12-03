"""The api package exists, `fbgc api` is registered, and MLflow is only a tracking extra."""

import re
import tomllib
from pathlib import Path

from typer.testing import CliRunner

import fbgc_api
from fbgc_pipeline.cli import app

REPO = Path(__file__).resolve().parents[2]
COLOUR = re.compile(r"\x1b\[[0-9;]*m")


def test_api_package_has_version() -> None:
    assert fbgc_api.__version__ == "0.1.0"


def test_fbgc_api_help_runs() -> None:
    result = CliRunner().invoke(app, ["api", "--help"])
    assert result.exit_code == 0, result.output
    assert "public read-only API" in COLOUR.sub("", result.output)


def test_mlflow_is_an_optional_extra_of_fbgc_ml() -> None:
    lock = tomllib.loads((REPO / "uv.lock").read_text(encoding="utf-8"))
    ml = next(package for package in lock["package"] if package["name"] == "fbgc-ml")
    required = {dependency["name"] for dependency in ml["dependencies"]}
    tracking = {dependency["name"] for dependency in ml["optional-dependencies"]["tracking"]}
    assert "mlflow-skinny" not in required
    assert "mlflow-skinny" in tracking
