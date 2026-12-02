"""The ml package exists, and `fbgc ml` is registered into the pipeline CLI."""

import re

from typer.testing import CliRunner

import fbgc_ml
from fbgc_pipeline.cli import app

ANSI_STYLE = re.compile(r"\x1b\[[0-9;]*m")  # CI forces colour, and Rich styles command names


def test_ml_package_has_version() -> None:
    assert fbgc_ml.__version__ == "0.1.0"


def test_fbgc_lists_the_ml_group() -> None:
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0, result.output
    assert "ml" in ANSI_STYLE.sub("", result.output).split()


def test_fbgc_ml_help_runs() -> None:
    result = CliRunner().invoke(app, ["ml", "--help"])
    assert result.exit_code == 0, result.output
    assert "Statistics and models" in result.output
