"""The ML library modules import on their own: no module needs `fbgc_pipeline.cli` loaded first."""

import subprocess
import sys

import pytest

FIRST_IMPORTS = (
    "fbgc_ml.publish.publish",
    "fbgc_ml.cli",
    "fbgc_ml.cli.common",
    "fbgc_ml.cli.modern_common",
    "fbgc_ml.cli.model",
    "fbgc_ml.cli.stability",
)


@pytest.mark.parametrize("module", FIRST_IMPORTS)
def test_a_module_imports_first_in_a_fresh_interpreter(module: str) -> None:
    done = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-800:]


def test_the_ml_group_is_registered_and_complete_after_a_cli_first_import() -> None:
    code = (
        "import fbgc_ml.cli\n"
        "from fbgc_pipeline.cli import app\n"
        "from typer.main import get_command\n"
        "group = get_command(app).commands['ml']\n"
        "assert 'stability' in group.commands and 'model' in group.commands, list(group.commands)\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-800:]
