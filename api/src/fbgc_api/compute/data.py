"""What a compute worker holds: the snapshot's arrays it needs, given once at process start."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

LABEL = "y"


@dataclass(frozen=True)
class ComputeData:
    frame: pd.DataFrame  # index pid: one float64 column per catalogue key, plus `y` (1 M, 0 F)
    split: pd.Series  # split_2019 by pid: "train", "test" or None
    predictions: dict[str, pd.DataFrame]  # run_id -> pid, repeat, fold, probability
    evaluations: dict[str, str]  # run_id -> "holdout" | "out_of_fold"

    def label(self) -> pd.Series:
        return self.frame[LABEL]
