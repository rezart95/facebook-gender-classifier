"""Write and read a results folder: `<root>/<run_id>/run.json` plus one Parquet file per table.

Real runs live under FBGC_PRIVATE_DIR/results, synthetic runs under data/results (committed).
Writing replaces the run's folder, so a rerun with the same run id leaves no stale table.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from fbgc_ml.results.identity import run_id
from fbgc_ml.results.schema import ResultsError, check_run, check_table, conform

RUN_FILE = "run.json"


@dataclass
class RunResults:
    run: dict[str, object]
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)

    @property
    def run_id(self) -> str:
        return str(self.run["run_id"])


def git_commit(repo: Path) -> str:
    try:
        done = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return done.stdout.strip()


def new_run(
    *,
    era: str,
    kind: str,
    model_type: str,
    source: str,
    params: dict[str, object],
    data_hash: str,
    seed: int | None,
    commit: str,
    cv_scheme: str | None = None,
) -> dict[str, object]:
    """A complete run.json record (mlflow_run_id is filled in by tracking, if used)."""
    return {
        "run_id": run_id(era, kind, source, params, data_hash),
        "era": era,
        "kind": kind,
        "model_type": model_type,
        "params": params,
        "cv_scheme": cv_scheme,
        "source": source,
        "fingerprint": data_hash,
        "git_commit": commit,
        "seed": seed,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "mlflow_run_id": None,
    }


def write_results(root: Path, results: RunResults) -> Path:
    """Replace the run's folder; a failure leaves the previous folder as it was."""
    check_run(results.run)
    folder = root / results.run_id
    checked = {}
    for name, frame in sorted(results.tables.items()):
        checked[name] = conform(name, frame)
        check_table(name, checked[name])
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=root))
    backup = staging.with_name(f"{staging.name}-old")
    try:
        text = json.dumps(results.run, indent=2, sort_keys=True, default=str) + "\n"
        (staging / RUN_FILE).write_text(text, encoding="utf-8", newline="\n")
        for name, table in checked.items():
            table.to_parquet(staging / f"{name}.parquet", index=False)
        if folder.exists():
            folder.rename(backup)
        try:
            staging.rename(folder)
        except OSError:
            if backup.exists():
                backup.rename(folder)
            raise
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    shutil.rmtree(backup, ignore_errors=True)
    return folder


def read_results(folder: Path) -> RunResults:
    path = folder / RUN_FILE
    if not path.is_file():
        raise ResultsError(f"{folder.name}: no {RUN_FILE}")
    run = json.loads(path.read_text(encoding="utf-8"))
    check_run(run)
    if run["run_id"] != folder.name:
        raise ResultsError(f"{folder.name}: run.json names another run")
    tables = {}
    for parquet in sorted(folder.glob("*.parquet")):
        frame = pd.read_parquet(parquet)
        check_table(parquet.stem, frame)
        tables[parquet.stem] = frame
    return RunResults(run, tables)


def run_folders(path: Path) -> list[Path]:
    """The run itself if `path` holds run.json, else every child folder that does."""
    if (path / RUN_FILE).is_file():
        return [path]
    return sorted(child for child in path.iterdir() if (child / RUN_FILE).is_file())
