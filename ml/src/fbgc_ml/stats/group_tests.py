"""M vs F for every feature, the 2019 way ("then") and the 2026 way ("now").

- Population: participants with a gender label and the feature observed. A feature that is
  constant there, or has fewer than 2 values in a group, is kept as a row with then_test
  "skipped" and no statistics, so the skipped features are listed in the table itself.
- Then: Shapiro-Wilk in each group; if both accept at 5%, a variance F-test, then Student's t
  (equal variances) or Welch; otherwise Mann-Whitney.
- Now: Hedges' g and the rank-biserial r with bootstrap intervals, the Mann-Whitney p, and
  Holm and BH adjustments of that p across all tested features and within each family.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fbgc_ml.stats.adjust import benjamini_hochberg, holm
from fbgc_ml.stats.effects import RESAMPLES, bootstrap_intervals
from fbgc_ml.stats.rtests import TestResult, shapiro_test, t_test, var_test, wilcox_test

ALPHA = 0.05
SKIPPED = "skipped"
STAT_COLUMNS = ("then_stat", "then_p", "g", "g_lo", "g_hi", "rb", "rb_lo", "rb_hi", "p_mw")


@dataclass(frozen=True)
class Decision:
    """The assumption path behind `then_test`; `variance` is only set when both groups accept."""

    normal_m: TestResult | None
    normal_f: TestResult | None
    variance: TestResult | None
    chosen: str


def decide(m: np.ndarray, f: np.ndarray) -> Decision:
    normal_m, normal_f = shapiro_test(m), shapiro_test(f)
    if normal_m and normal_f and min(normal_m.p_value, normal_f.p_value) >= ALPHA:
        variance = var_test(m, f)
        chosen = "student" if variance.p_value >= ALPHA else "welch"
        return Decision(normal_m, normal_f, variance, chosen)
    return Decision(normal_m, normal_f, None, "mann_whitney")


def then_test(m: np.ndarray, f: np.ndarray) -> tuple[str, float, float]:
    chosen = decide(m, f).chosen
    if chosen == "mann_whitney":
        result = wilcox_test(m, f)
    else:
        result = t_test(m, f, equal_var=chosen == "student")
    return chosen, result.statistic, result.p_value


def feature_row(key: str, m: np.ndarray, f: np.ndarray, resamples: int) -> dict[str, object]:
    row: dict[str, object] = {"feature_key": key, "n_f": len(f), "n_m": len(m)}
    pooled = np.concatenate([m, f])
    if min(len(m), len(f)) < 2 or np.ptp(pooled) == 0:
        return {**row, "then_test": SKIPPED, **dict.fromkeys(STAT_COLUMNS, np.nan)}
    name, stat, p_value = then_test(m, f)
    effects = bootstrap_intervals(m, f, key, resamples)
    return {
        **row,
        "then_test": name,
        "then_stat": stat,
        "then_p": p_value,
        **effects,
        "p_mw": wilcox_test(m, f).p_value,
    }


def adjust_columns(table: pd.DataFrame, families: Mapping[str, str]) -> pd.DataFrame:
    out = table.copy()
    p_mw = out["p_mw"].to_numpy(dtype=float)
    out["p_holm"], out["p_bh"] = holm(p_mw), benjamini_hochberg(p_mw)
    out["p_holm_family"] = np.nan
    out["p_bh_family"] = np.nan
    family = out["feature_key"].map(families)
    for _, index in out.groupby(family).groups.items():
        p = out.loc[index, "p_mw"].to_numpy(dtype=float)
        out.loc[index, "p_holm_family"] = holm(p)
        out.loc[index, "p_bh_family"] = benjamini_hochberg(p)
    return out


def group_tests(
    features: pd.DataFrame,
    label: pd.Series,
    families: Mapping[str, str],
    resamples: int = RESAMPLES,
) -> pd.DataFrame:
    """One row per feature column of `features`; `label` is 1 for M, 0 for F (same index)."""
    rows = []
    for key in features.columns:
        values = features[key]
        ok = values.notna() & label.notna()
        m = values[ok & (label == 1.0)].to_numpy(dtype=float)
        f = values[ok & (label == 0.0)].to_numpy(dtype=float)
        rows.append(feature_row(str(key), m, f, resamples))
    return adjust_columns(pd.DataFrame(rows), families)
