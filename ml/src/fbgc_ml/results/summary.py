"""Light reads of results folders: every run.json under a root, and a run's summary metrics.

Summary rows are the ones with no fold (and, from 2b on, no repeat): the overall values.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from fbgc_ml.results.folder import RUN_FILE


def run_records(root: Path) -> list[tuple[Path, dict]]:
    """(folder, run.json) for every results folder directly under `root`, sorted by name."""
    return [
        (run_file.parent, json.loads(run_file.read_text(encoding="utf-8")))
        for run_file in sorted(root.glob(f"*/{RUN_FILE}"))
    ]


def summary_metrics(folder: Path) -> dict[str, float]:
    frame = pd.read_parquet(folder / "metrics.parquet")
    summary = frame["fold"].isna()
    if "repeat" in frame.columns:
        summary &= frame["repeat"].isna()
    rows = frame[summary]
    return dict(zip(rows["metric"].astype(str), rows["value"].astype(float), strict=True))
