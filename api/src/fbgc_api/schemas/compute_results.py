"""Response models of the compute endpoints. Numbers that can be undefined are nullable.

(`GroupTestOutcome`, not `TestOutcome`: pytest would try to collect a `Test*` class.)
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from fbgc_api.schemas.common import Number


class Shapiro(BaseModel):
    w: Number
    p: Number


class VarianceTest(BaseModel):
    f: Number
    df1: Number
    df2: Number
    p: Number


class Assumptions(BaseModel):
    shapiro_m: Shapiro | None
    shapiro_f: Shapiro | None
    variance: VarianceTest


class Decision(BaseModel):
    normal_m: bool
    normal_f: bool
    equal_variances: bool | None
    chosen: str


class GroupTestOutcome(BaseModel):
    test: str
    statistic: Number
    p_value: Number
    df: Number


class Effects(BaseModel):
    g: Number
    g_lo: Number
    g_hi: Number
    rb: Number
    rb_lo: Number
    rb_hi: Number


class GroupTestResult(BaseModel):
    feature: str
    transform: str
    test: str
    n_f: int
    n_m: int
    n_dropped: int
    assumptions: Assumptions
    decision: Decision | None
    result: GroupTestOutcome
    effects: Effects
    p_mann_whitney: Number
    resamples: int


class Confusion(BaseModel):
    tp: int
    fp: int
    tn: int
    fn: int


class MetricSummary(BaseModel):
    value: Number
    mean: Number
    sd: Number


class ThresholdResult(BaseModel):
    run_id: str
    threshold: float
    evaluation: Literal["holdout", "out_of_fold"]
    n_repeats: int
    n: int
    confusion: Confusion
    metrics: dict[str, MetricSummary]


class Coefficient(BaseModel):
    term: str
    estimate: Number
    std_error: Number
    z: Number
    p_value: Number
    odds_ratio: Number


class Separation(BaseModel):
    flag: bool
    max_abs_estimate_over_se: Number
    share_fitted_at_0_or_1: Number


class QuickCv(BaseModel):
    folds: int
    folds_failed: int
    folds_with_warnings: int
    n_scored: int
    roc_auc: Number
    accuracy: Number
    balanced_accuracy: Number
    brier: Number
    always_f_accuracy: Number
    exploratory: Literal[True]
    note: str


class LogitResult(BaseModel):
    features: list[str]
    rows: str
    n_used: int
    n_dropped_missing: int
    coefficients: list[Coefficient]
    aliased: list[str]
    deviance: Number
    null_deviance: Number
    aic: Number
    iterations: int
    converged: bool
    warnings: list[str]
    separation: Separation
    cv: QuickCv | None
