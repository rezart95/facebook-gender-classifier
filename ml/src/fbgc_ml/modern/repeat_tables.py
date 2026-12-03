"""Per-repetition metrics (pooled out-of-fold), the overall spread, calibration, thresholds.

Overall rows have neither repeat nor fold and are named `<metric>.mean|sd|p025|p975`, plus
`<metric>.n_finite` when some repetition left the metric undefined (see `spread`).
The threshold table counts every person once per repetition (counts summed over repeats).
"""

from __future__ import annotations

import pandas as pd

from fbgc_ml.evaluation.calibration import calibration_bins, calibration_line
from fbgc_ml.evaluation.metrics import METRICS, baselines, binary_metrics, spread
from fbgc_ml.modern.fold_tables import metric_rows
from fbgc_ml.replication.scoring import threshold_table

CALIBRATION = ("calibration.intercept", "calibration.slope")


def repeat_values(rows: pd.DataFrame) -> dict[str, float]:
    y, probability = rows["y"].to_numpy(), rows["probability"].to_numpy()
    values = binary_metrics(y, probability, rows["predicted"].to_numpy())
    intercept, slope = calibration_line(y, probability)
    values.update({CALIBRATION[0]: intercept, CALIBRATION[1]: slope})
    return values


def summary_tables(oof: pd.DataFrame) -> dict[str, pd.DataFrame]:
    repeats = sorted({int(r) for r in oof["repeat"].tolist()})
    per_repeat = {r: repeat_values(oof[oof["repeat"] == r]) for r in repeats}
    overall: dict[str, float] = {}
    for name in (*METRICS, *CALIBRATION):
        for stat, value in spread([values[name] for values in per_repeat.values()]).items():
            overall[f"{name}.{stat}"] = value
    first = oof[oof["repeat"] == min(per_repeat)]
    overall.update(baselines(first["y"].to_numpy()))
    metrics = pd.concat(
        [
            *(metric_rows(values, repeat, None) for repeat, values in per_repeat.items()),
            metric_rows(overall, None, None),
        ],
        ignore_index=True,
    )
    y, probability = oof["y"].astype("float64"), oof["probability"]
    return {
        "metrics": metrics,
        "calibration": calibration_bins(oof["y"].to_numpy(), probability.to_numpy()),
        "thresholds": threshold_table(y.reset_index(drop=True), probability.reset_index(drop=True)),
    }
