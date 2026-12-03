"""The one adapter between stored predictions and `compute/threshold` (spec §7.2, 2b §9).

Contract: at most one probability per (pid, repeat); each from a model that never saw that pid;
every pid is a participant of the snapshot. Every repeat is read. A run is `out_of_fold` when
every row has a fold (2b's nested CV) and `holdout` otherwise (2a's test-set probabilities,
repeat 0, fold null).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, Protocol

import pandas as pd

from fbgc_api.snapshot.model import RunTables

COLUMNS = ["pid", "repeat", "fold", "probability"]
Evaluation = Literal["holdout", "out_of_fold"]


class PredictionSource(Protocol):
    def predictions(self, run_id: str) -> pd.DataFrame: ...  # pid, repeat, fold, probability

    def evaluation(self, run_id: str) -> Evaluation: ...


class SnapshotPredictions:
    def __init__(self, runs: Mapping[str, RunTables]) -> None:
        self.runs = runs

    def predictions(self, run_id: str) -> pd.DataFrame:
        run = self.runs.get(run_id)
        if run is None or "predictions" not in run.tables:
            return pd.DataFrame(columns=COLUMNS)
        return run.tables["predictions"][COLUMNS].reset_index(drop=True)

    def evaluation(self, run_id: str) -> Evaluation:
        frame = self.predictions(run_id)
        has_fold = len(frame) > 0 and bool(frame["fold"].notna().all())
        return "out_of_fold" if has_fold else "holdout"

    def runs_with_predictions(self) -> list[str]:
        return [run_id for run_id, run in self.runs.items() if "predictions" in run.tables]
