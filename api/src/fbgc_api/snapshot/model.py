"""The frozen in-memory snapshot every request reads; it changes only on restart."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import pandas as pd

from fbgc_ml.data.analysis import AnalysisData

RESULT_TABLES = {  # API name -> database table
    "metrics": "model_metrics",
    "coefficients": "model_coefficients",
    "stepwise": "stepwise_trace",
    "thresholds": "model_thresholds",
    "predictions": "predictions",
    "group_tests": "group_tests",
    "correlations": "scale_correlations",
    "calibration": "calibration_bins",
    "importance": "feature_importance",
    "permutation": "permutation_scores",
}


@dataclass(frozen=True)
class RunTables:
    row: dict[str, Any]  # the model_runs row
    tables: dict[str, pd.DataFrame]  # API name -> this run's rows (no run_id), non-empty only

    def has(self) -> list[str]:
        return sorted(self.tables)


@dataclass(frozen=True)
class Snapshot:
    data: AnalysisData  # participants sorted by pid; features in catalogue order, NaN if missing
    catalogue_rows: pd.DataFrame  # feature_catalogue in display order
    runs: dict[str, RunTables]  # in created_at order
    traces: dict[str, dict[str, Any]]  # trace_id -> {"profile_label", "stages"}
    source: str  # "synthetic" or "private"
    fingerprint: str
    loaded_at: datetime
    counts: dict[str, int]  # rows per database table
