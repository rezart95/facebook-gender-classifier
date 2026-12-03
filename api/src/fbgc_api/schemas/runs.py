"""Model runs and their stored results tables (2a, plus 2b's repeats and 2026 tables)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from fbgc_api.schemas.common import Number, OptionalInt


class RunQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    era: Literal["2019", "2026"] | None = None
    kind: str | None = Field(default=None, max_length=32)
    source: Literal["synthetic", "private"] | None = None


class RunItem(BaseModel):
    run_id: str
    era: str
    kind: str | None
    model_type: str
    cv_scheme: str | None
    source: str
    created_at: datetime
    params: dict[str, Any]
    has: list[str]


class MetricQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prefix: str | None = Field(default=None, max_length=64)
    repeat: int | None = Field(default=None, ge=0)
    fold: int | None = Field(default=None, ge=0)


class MetricItem(BaseModel):
    metric: str
    repeat: OptionalInt
    fold: OptionalInt
    value: Number


class CoefficientItem(BaseModel):
    feature_key: str
    estimate: Number
    std_error: Number
    stat: Number
    p_value: Number
    odds_ratio: Number
    catalogue_key: str | None


class StepItem(BaseModel):
    step: int
    action: str
    feature_key: str | None
    aic: Number


class ThresholdItem(BaseModel):
    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int


class GroupTestQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    family: str | None = Field(default=None, max_length=64)
    sort: Literal["key", "p_bh", "abs_g"] = "key"


class GroupTestItem(BaseModel):
    feature_key: str
    family: str | None
    n_f: int
    n_m: int
    then_test: str
    then_stat: Number
    then_p: Number
    g: Number
    g_lo: Number
    g_hi: Number
    rb: Number
    rb_lo: Number
    rb_hi: Number
    p_mw: Number
    p_holm: Number
    p_bh: Number
    p_holm_family: Number
    p_bh_family: Number


class CorrelationItem(BaseModel):
    a: str
    b: str
    rho: Number
    n: int


class CalibrationItem(BaseModel):
    bin: int
    mean_predicted: Number
    observed: Number
    n: int


class ImportanceItem(BaseModel):
    feature_key: str
    measure: str
    value: Number
    lo: Number
    hi: Number


class PermutationItem(BaseModel):
    permutation: int
    metric: str
    value: Number
