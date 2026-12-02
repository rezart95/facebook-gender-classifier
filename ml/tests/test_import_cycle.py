"""The ML library modules import on their own: no module needs `fbgc_pipeline.cli` loaded first."""

import subprocess
import sys


def test_the_publish_module_imports_in_a_fresh_interpreter() -> None:
    done = subprocess.run(
        [sys.executable, "-c", "import fbgc_ml.publish.publish"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-800:]
