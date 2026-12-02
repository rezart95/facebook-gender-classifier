"""M vs F on one feature, live: the 2a assumption path, the chosen test and bootstrap effects.

- Population (2a §5): labelled participants with the feature observed. `log` keeps values > 0
  and `sqrt` values >= 0 (the rest are counted as dropped).
- `auto` follows `fbgc_ml.stats.group_tests.then_test`: Shapiro-Wilk in each group; if both
  accept at 5%, the variance F-test picks Student or Welch; otherwise Mann-Whitney.
- Effects: Hedges' g and the rank-biserial r with percentile intervals, seeded per feature by
  `effects.feature_rng`, so a request repeats exactly and matches the stored group tests.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from fbgc_api.compute.refusal import ComputeRefusalError
from fbgc_ml.stats.effects import bootstrap_intervals
from fbgc_ml.stats.group_tests import ALPHA
from fbgc_ml.stats.rtests import TestResult, shapiro_test, t_test, var_test, wilcox_test

MIN_PER_GROUP = 3


def transformed(values: pd.Series, transform: str) -> pd.Series:
    if transform == "log":
        kept = values[values > 0]
        return pd.Series(np.log(kept.to_numpy(dtype=float)), index=kept.index)
    if transform == "sqrt":
        kept = values[values >= 0]
        return pd.Series(np.sqrt(kept.to_numpy(dtype=float)), index=kept.index)
    return values


def groups(
    values: pd.Series, label: pd.Series, transform: str
) -> tuple[np.ndarray, np.ndarray, int]:
    """(m, f, n_dropped) on the labelled rows where the feature is observed."""
    observed = values[values.notna() & label.notna()]
    kept = transformed(observed, transform)
    y = label.loc[kept.index]
    m = kept[y == 1.0].to_numpy(dtype=float)
    f = kept[y == 0.0].to_numpy(dtype=float)
    return m, f, len(observed) - len(kept)


def shapiro_block(result: TestResult | None) -> dict[str, float] | None:
    return None if result is None else {"w": result.statistic, "p": result.p_value}


def decide(m: np.ndarray, f: np.ndarray) -> dict[str, Any]:
    """The `auto` decision path, with the same rule as the stored group tests."""
    normal_m, normal_f = shapiro_test(m), shapiro_test(f)
    accepts_m = normal_m is not None and normal_m.p_value >= ALPHA
    accepts_f = normal_f is not None and normal_f.p_value >= ALPHA
    equal: bool | None = None
    if accepts_m and accepts_f:
        equal = var_test(m, f).p_value >= ALPHA
        chosen = "student" if equal else "welch"
    else:
        chosen = "mann_whitney"
    return {
        "normal_m": accepts_m,
        "normal_f": accepts_f,
        "equal_variances": equal,
        "chosen": chosen,
    }


def run_test(name: str, m: np.ndarray, f: np.ndarray) -> dict[str, Any]:
    if name == "mann_whitney":
        result = wilcox_test(m, f)
        return {"test": name, "statistic": result.statistic, "p_value": result.p_value, "df": None}
    result = t_test(m, f, equal_var=name == "student")
    return {
        "test": name,
        "statistic": result.statistic,
        "p_value": result.p_value,
        "df": result.parameter[0],
    }


def group_test(
    key: str, values: pd.Series, label: pd.Series, transform: str, test: str, resamples: int
) -> dict[str, Any]:
    """`values` and `label` share the pid index; `label` is 1 for M, 0 for F, NaN otherwise."""
    m, f, dropped = groups(values, label, transform)
    if min(len(m), len(f)) < MIN_PER_GROUP or np.ptp(np.concatenate([m, f])) == 0:
        raise ComputeRefusalError(
            "not_testable",
            f"needs at least {MIN_PER_GROUP} values per group and a non-constant feature",
            {"n_m": len(m), "n_f": len(f)},
        )
    variance = var_test(m, f)
    decision = decide(m, f)
    chosen = decision["chosen"] if test == "auto" else test
    return {
        "feature": key,
        "transform": transform,
        "test": test,
        "n_f": len(f),
        "n_m": len(m),
        "n_dropped": dropped,
        "assumptions": {
            "shapiro_m": shapiro_block(shapiro_test(m)),
            "shapiro_f": shapiro_block(shapiro_test(f)),
            "variance": {
                "f": variance.statistic,
                "df1": variance.parameter[0],
                "df2": variance.parameter[1],
                "p": variance.p_value,
            },
        },
        "decision": decision if test == "auto" else None,
        "result": run_test(chosen, m, f),
        "effects": bootstrap_intervals(m, f, key, resamples),
        "p_mann_whitney": wilcox_test(m, f).p_value,
        "resamples": resamples,
    }
