"""Results tables to database rows: one model class per table, NaN and NA become NULL."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from fbgc_core.db.models import (
    Base,
    CalibrationBin,
    FeatureImportance,
    GroupTest,
    ModelCoefficient,
    ModelMetric,
    ModelThreshold,
    PermutationScore,
    Prediction,
    ScaleCorrelation,
    StepwiseStep,
)
from fbgc_ml.results.folder import RunResults

TABLE_MODELS: dict[str, type[Base]] = {
    "metrics": ModelMetric,
    "coefficients": ModelCoefficient,
    "stepwise": StepwiseStep,
    "thresholds": ModelThreshold,
    "predictions": Prediction,
    "group_tests": GroupTest,
    "correlations": ScaleCorrelation,
    "calibration": CalibrationBin,
    "importance": FeatureImportance,
    "permutation": PermutationScore,
}

REQUIRED = {"metrics": "value", "predictions": "probability"}  # a NaN there is not stored


def plain(value: Any) -> Any:
    """A Python value for the driver: None for NaN/NA, int/float/str otherwise."""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, np.generic):
        return plain(value.item())
    return value


def table_rows(run_id: str, name: str, frame: pd.DataFrame) -> list[dict[str, Any]]:
    if name in REQUIRED:
        frame = frame[frame[REQUIRED[name]].notna()]
    records = frame.astype(object).to_dict("records")
    return [{"run_id": run_id, **{str(k): plain(v) for k, v in row.items()}} for row in records]


def run_row(results: RunResults) -> dict[str, Any]:
    run = results.run
    return {
        "run_id": results.run_id,
        "era": run["era"],
        "kind": run["kind"],
        "model_type": run["model_type"],
        "params": run["params"],
        "cv_scheme": run["cv_scheme"],
        "created_at": datetime.fromisoformat(str(run["created_at"])),
        "mlflow_run_id": run["mlflow_run_id"],
        "source": run["source"],
    }


def split_rows(results: RunResults) -> list[dict[str, str]]:
    split = results.tables.get("split_2019")
    if split is None:
        return []
    return [
        {"pid": str(p), "split": str(s)} for p, s in zip(split["pid"], split["split"], strict=True)
    ]
