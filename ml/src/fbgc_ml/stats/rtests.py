"""The tests the thesis ran, with R's defaults (stats shapiro.test, var.test, t.test, wilcox.test).

Each returns (statistic, p value, parameter). M is always the first sample, as in tesi.R.
`wilcox_test` is exact when both groups have fewer than 50 values and there are no ties,
otherwise the normal approximation with continuity and tie corrections, as R chooses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from scipy import stats

EXACT_LIMIT = 50


@dataclass(frozen=True)
class TestResult:
    statistic: float
    p_value: float
    parameter: tuple[float, ...] = ()


def shapiro_test(x: np.ndarray) -> TestResult | None:
    """None when R would refuse: fewer than 3 values or all values identical."""
    if len(x) < 3 or np.ptp(x) == 0:
        return None
    result = stats.shapiro(x)
    return TestResult(float(result.statistic), float(result.pvalue))


def var_test(x: np.ndarray, y: np.ndarray) -> TestResult:
    df_x, df_y = len(x) - 1, len(y) - 1
    ratio = float(np.var(x, ddof=1) / np.var(y, ddof=1))
    below = float(stats.f.cdf(ratio, df_x, df_y))
    p_value = 2 * min(below, 1 - below)
    return TestResult(ratio, p_value, (float(df_x), float(df_y)))


def t_test(x: np.ndarray, y: np.ndarray, equal_var: bool) -> TestResult:
    result = cast(Any, stats.ttest_ind(x, y, equal_var=equal_var))  # scipy's result is untyped
    return TestResult(float(result.statistic), float(result.pvalue), (float(result.df),))


def wilcox_test(x: np.ndarray, y: np.ndarray) -> TestResult:
    """R's W: the rank-sum of `x` minus nx(nx+1)/2 (the Mann-Whitney U of `x`)."""
    pooled = np.concatenate([x, y])
    ties = len(np.unique(pooled)) < len(pooled)
    exact = len(x) < EXACT_LIMIT and len(y) < EXACT_LIMIT and not ties
    result: Any = stats.mannwhitneyu(
        x,
        y,
        alternative="two-sided",
        use_continuity=True,
        method="exact" if exact else "asymptotic",
    )
    return TestResult(float(result.statistic), float(result.pvalue))
