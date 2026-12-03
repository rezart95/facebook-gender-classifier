"""How closely R and Python must agree (spec 2c §3.1 and §3.3), shared by the R comparisons.

A tolerance is relative with an absolute floor; EXACT means equal. NaN equals NaN only.
`metric_tolerance` says how a replication or chapter-1 metric is compared, or None when the
metric is Python-only (the nine-term diagnosis, availability flags, near ties).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Tolerance:
    rel: float = 0.0
    abs: float = 0.0
    log_scale: bool = False


EXACT = Tolerance()
FIT = Tolerance(rel=1e-6)
P_VALUE = Tolerance(rel=1e-4, abs=1e-12)
COEFFICIENT_P = Tolerance(rel=1e-6, abs=1e-12)
DESCRIPTIVE = Tolerance(rel=1e-12)
SHAPIRO_W = Tolerance(rel=1e-5)
ODDS_RATIO = Tolerance(rel=1e-6, abs=1e-12, log_scale=True)
DRIFT = Tolerance(rel=1e-8, abs=1e-12)  # cross-CPU noise of ill-conditioned fits passes

EXACT_PREFIXES = ("data.", "test.", "glm.", "cv.")
FIT_METRICS = frozenset(
    {"model.aic", "model.deviance"}
    | {f"separation.{n}" for n in ("max_abs_z", "max_abs_estimate", "max_std_error")}
    | {"separation.share_fitted_extreme"}
)
STEP_FIT_SUFFIXES = (".start_aic", ".final_aic")
STEP_EXACT_SUFFIXES = (".terms", ".moves", ".rows_changed_error", ".aic_not_improved")
DESCRIPTIVE_SUFFIXES = frozenset(
    {"n", "min", "q1", "median", "mean", "sd", "q3", "max", "n_m", "n_f"}
    | {"reference_range_low", "reference_range_high", "mean_ci_low", "mean_ci_high"}
)


def close(python: float | None, r: float | None, tolerance: Tolerance) -> bool:
    if python is None or r is None:
        return python is None and r is None
    a, b = float(python), float(r)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if a == b:  # equal infinities too: inf - inf would be NaN below
        return True
    if math.isinf(a) or math.isinf(b):  # a relative tolerance of inf would accept anything
        return False
    if tolerance.log_scale:
        if a <= 0 or b <= 0:
            return a == b
        a, b = math.log(a), math.log(b)
    if tolerance == EXACT:
        return a == b
    return abs(a - b) <= max(tolerance.abs, tolerance.rel * max(abs(a), abs(b)))


def chapter1_tolerance(name: str) -> Tolerance:
    """s1_<k>.<statistic>: descriptives, Shapiro's W, other statistics, p values."""
    rest = name.split(".", 1)[1]
    if rest in DESCRIPTIVE_SUFFIXES:
        return DESCRIPTIVE
    if rest.endswith(".p"):
        return P_VALUE
    return SHAPIRO_W if rest.startswith("shapiro") else FIT


def metric_tolerance(name: str) -> Tolerance | None:
    if name.startswith("s1_"):
        return chapter1_tolerance(name)
    if name.startswith(("or.", "or01.")):
        return ODDS_RATIO
    if name in FIT_METRICS:
        return FIT
    if name == "model.n_used" or name.startswith(EXACT_PREFIXES):
        return EXACT
    if name.startswith(("step_null.", "step_script.")):
        if name.endswith(STEP_FIT_SUFFIXES):
            return FIT
        if name.endswith(STEP_EXACT_SUFFIXES):
            return EXACT
    return None
