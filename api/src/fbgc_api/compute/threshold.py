"""Confusion and metrics of a run's stored predictions at one threshold.

- Labels: 1 for M (the positive class, the 2019 coding), 0 for F; unlabelled pids are left out.
  Rows with a NaN probability are left out too (never counted as F), as 2a's
  `fbgc_ml.replication.scoring.confusion` does; a repeat left with no rows is dropped.
- A row is classified M when its probability is strictly above the threshold (as 2a scores).
- Repeated CV (2b): every repeat is scored; `confusion` sums the counts over repeats (each person
  counted once per repeat, as `model_thresholds` stores them), `value` is computed from those
  sums, and `mean`/`sd` summarise the per-repeat values (sd is null with one repeat). `n` is
  persons x repeats; with no scored rows `n_repeats` and `n` are 0 and every metric is null.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

METRICS = (
    "accuracy",
    "sensitivity",
    "specificity",
    "precision",
    "balanced_accuracy",
    "f1",
    "always_f_accuracy",
)


def ratio(top: float, bottom: float) -> float:
    return top / bottom if bottom else math.nan


def confusion(y: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, int]:
    scored = ~(np.isnan(y) | np.isnan(probability))
    truth, guess = y[scored] == 1.0, probability[scored] > threshold
    return {
        "tp": int((truth & guess).sum()),
        "fp": int((~truth & guess).sum()),
        "tn": int((~truth & ~guess).sum()),
        "fn": int((truth & ~guess).sum()),
    }


def metrics(table: dict[str, int]) -> dict[str, float]:
    tp, fp, tn, fn = (table[key] for key in ("tp", "fp", "tn", "fn"))
    sensitivity, specificity = ratio(tp, tp + fn), ratio(tn, tn + fp)
    n = tp + fp + tn + fn
    return {
        "accuracy": ratio(tp + tn, n),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": ratio(tp, tp + fp),
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "always_f_accuracy": ratio(tn + fp, n),
    }


def finite(value: float) -> float | None:
    return None if math.isnan(value) else float(value)


def summary(pooled: float, per_repeat: list[float]) -> dict[str, float | None]:
    values = np.array(per_repeat, dtype=float)
    values = values[~np.isnan(values)]
    mean = float(values.mean()) if len(values) else math.nan
    sd = float(values.std(ddof=1)) if len(values) > 1 else math.nan
    return {"value": finite(pooled), "mean": finite(mean), "sd": finite(sd)}


def threshold_report(
    predictions: pd.DataFrame, label: pd.Series, threshold: float
) -> dict[str, Any]:
    """`predictions` has pid, repeat, fold, probability; `label` is indexed by pid."""
    y = predictions["pid"].map(label).to_numpy(dtype=float)
    scored = predictions.assign(y=y)[~np.isnan(y) & predictions["probability"].notna().to_numpy()]
    tables = {
        int(repeat): confusion(
            group["y"].to_numpy(), group["probability"].to_numpy(dtype=float), threshold
        )
        for repeat, group in scored.groupby("repeat", sort=True)
    }
    pooled = {key: sum(table[key] for table in tables.values()) for key in ("tp", "fp", "tn", "fn")}
    per_repeat = [metrics(table) for table in tables.values()]
    totals = metrics(pooled)
    return {
        "threshold": threshold,
        "n_repeats": len(tables),
        "n": sum(pooled.values()),
        "confusion": pooled,
        "metrics": {
            name: summary(totals[name], [values[name] for values in per_repeat]) for name in METRICS
        },
    }
