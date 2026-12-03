"""Without the fbgc-ml[tracking] extra, `fbgc ml` stops before computing, with a clean message."""

import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from fbgc_pipeline.cli import app


@pytest.mark.parametrize("command", [["group-tests"], ["replicate"], ["model"], ["stability"]])
def test_a_missing_extra_stops_before_any_work(
    command: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "mlflow", None)  # `import mlflow` now raises ImportError
    out = tmp_path / "results"
    args = ["ml", *command, "--source", "synthetic", "--out", str(out)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1
    assert "fbgc-ml[tracking]" in result.output
    assert "Traceback" not in result.output
    assert not out.exists()  # nothing was computed or written
