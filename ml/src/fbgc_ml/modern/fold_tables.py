"""From fold results to per-row tables and per-fold metric rows.

Every out-of-fold row keeps its probability (prevalence scale) and the class it got at its
own fold's threshold. Metric rows are (metric, repeat, fold, value). A fold's rows also carry
its diagnostics and, as `inner.<key>`, the counted diagnostics of its inner fits.
"""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Real

import numpy as np
import pandas as pd

from fbgc_ml.cv.nested import FoldResult
from fbgc_ml.evaluation.metrics import binary_metrics

METRIC_COLUMNS = ["metric", "repeat", "fold", "value"]


def metric_rows(values: dict[str, float], repeat: int | None, fold: int | None) -> pd.DataFrame:
    rows = [
        {"metric": name, "repeat": repeat, "fold": fold, "value": float(value)}
        for name, value in values.items()
    ]
    return pd.DataFrame(rows, columns=METRIC_COLUMNS)


def out_of_fold(folds: Sequence[FoldResult], y: np.ndarray, pids: pd.Index) -> pd.DataFrame:
    """One row per (repeat, test row): pid, repeat, fold, probability, y, predicted."""
    parts = [
        pd.DataFrame(
            {
                "pid": pids[result.test].astype(str),
                "repeat": result.repeat,
                "fold": result.fold,
                "probability": result.probability,
                "y": y[result.test],
                "predicted": (result.probability > result.threshold).astype(np.int64),
            }
        )
        for result in folds
    ]
    return pd.concat(parts, ignore_index=True)


def predictions_table(oof: pd.DataFrame) -> pd.DataFrame:
    return oof[["pid", "repeat", "fold", "probability"]].sort_values(["repeat", "pid"])


def fold_values(result: FoldResult, rows: pd.DataFrame) -> dict[str, float]:
    values = binary_metrics(
        rows["y"].to_numpy(), rows["probability"].to_numpy(), rows["predicted"].to_numpy()
    )
    values["threshold"] = result.threshold
    values["inner_log_loss"] = result.inner_log_loss
    for name, value in sorted(result.params.items()):
        if isinstance(value, Real) and not isinstance(value, bool):
            values[f"param.{name}"] = float(value)
    values.update(result.diagnostics)
    values.update({f"inner.{key}": value for key, value in result.inner_diagnostics.items()})
    return values


def fold_metric_rows(folds: Sequence[FoldResult], oof: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for result in folds:
        rows = oof[(oof["repeat"] == result.repeat) & (oof["fold"] == result.fold)]
        parts.append(metric_rows(fold_values(result, rows), result.repeat, result.fold))
    return pd.concat(parts, ignore_index=True)
