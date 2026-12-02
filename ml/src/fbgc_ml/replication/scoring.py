"""Test-set scoring with R's semantics (stepwise.R and predict.glm).

`plogis(predict(fit, newdata = X.test))`: a row with a missing value in any estimated term gets
NA and drops out of `table()`, which is how 70 test rows became 62 in the thesis. A row is
classified M when its probability is strictly above the threshold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

from fbgc_ml.glm.fit import GlmFit
from fbgc_ml.glm.frame import INTERCEPT

THRESHOLDS = np.round(np.arange(1, 100) / 100, 2)  # 0.01..0.99, 0.42 included
FINE_THRESHOLDS = np.round(np.arange(1, 1000) / 1000, 3)  # the 2019 search, widened (a flaw)
GRID_2019 = np.arange(400, 431) / 1000  # seq(0.4, 0.43, by = 0.001); integer steps keep 0.43
CUTS = (0.5, 0.42)


def predict_probability(fit: GlmFit, frame: pd.DataFrame) -> pd.Series:
    """P(M) per row of `frame`; NaN where an estimated term is missing (R's na.pass)."""
    estimated = [
        (name, value)
        for name, value in zip(fit.names, fit.coefficients, strict=True)
        if not np.isnan(value)
    ]
    eta = np.zeros(len(frame))
    for name, value in estimated:
        eta = eta + value * (1.0 if name == INTERCEPT else frame[name].to_numpy(dtype=float))
    return pd.Series(expit(eta), index=frame.index, name="probability")


def confusion(y: pd.Series, probability: pd.Series, threshold: float) -> dict[str, int]:
    scored = probability.notna() & y.notna()
    truth, guess = y[scored] == 1.0, probability[scored] > threshold
    return {
        "tp": int((truth & guess).sum()),
        "fp": int((~truth & guess).sum()),
        "tn": int((~truth & ~guess).sum()),
        "fn": int((truth & ~guess).sum()),
    }


def accuracy(table: dict[str, int]) -> float:
    total = sum(table.values())
    return (table["tp"] + table["tn"]) / total if total else float("nan")


def threshold_table(y: pd.Series, probability: pd.Series) -> pd.DataFrame:
    rows = [{"threshold": float(t), **confusion(y, probability, float(t))} for t in THRESHOLDS]
    return pd.DataFrame(rows)


def winning_thresholds(
    y: pd.Series, probability: pd.Series, grid: np.ndarray = FINE_THRESHOLDS
) -> tuple[np.ndarray, float]:
    """Every threshold on `grid` reaching the best accuracy, and that accuracy; no winners and
    NaN when no row is scored."""
    scores = np.array([accuracy(confusion(y, probability, float(t))) for t in grid])
    if np.isnan(scores).all():
        return np.array([]), float("nan")
    best = float(np.nanmax(scores))
    return grid[np.isclose(scores, best, rtol=0, atol=1e-12)], best


def best_thresholds(
    y: pd.Series, probability: pd.Series, grid: np.ndarray = FINE_THRESHOLDS
) -> tuple[float, float, float]:
    """(lowest, highest) threshold reaching the best accuracy on `grid`, and that accuracy;
    NaN for all three when no row is scored."""
    winners, best = winning_thresholds(y, probability, grid)
    if not len(winners):
        return float("nan"), float("nan"), float("nan")
    return float(winners.min()), float(winners.max()), best


def cut_metrics(prefix: str, y: pd.Series, probability: pd.Series) -> dict[str, float]:
    """Accuracy and confusion at 0.5 and 0.42, the tuned range on the 2019 grid, and whether
    0.42 is itself among the winning thresholds (the range alone can span a gap)."""
    out: dict[str, float] = {}
    for threshold in CUTS:
        table = confusion(y, probability, threshold)
        out[f"{prefix}.accuracy_at_{threshold}"] = accuracy(table)
        out.update({f"{prefix}.{key}_at_{threshold}": float(v) for key, v in table.items()})
    winners, best = winning_thresholds(y, probability, GRID_2019)
    low, high = (float(winners.min()), float(winners.max())) if len(winners) else (np.nan,) * 2
    out[f"{prefix}.tuned_2019_low"], out[f"{prefix}.tuned_2019_high"] = low, high
    out[f"{prefix}.tuned_2019_accuracy"] = best
    has_042 = bool(np.isclose(winners, CUTS[1], rtol=0, atol=1e-9).any())
    out[f"{prefix}.tuned_2019_has_042"] = (1.0 if has_042 else 0.0) if len(winners) else np.nan
    return out


def always_f_accuracy(y: pd.Series, probability: pd.Series) -> float:
    """The baseline that calls everyone F, on the rows that got a prediction."""
    scored = y[probability.notna() & y.notna()]
    return float((scored == 0.0).mean()) if len(scored) else float("nan")
