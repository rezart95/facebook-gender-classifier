"""Per-feature distributions and the feature matrix."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from fbgc_api.schemas.common import Number

MAX_MATRIX_KEYS = 20


class DistributionQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bins: int = Field(default=30, ge=5, le=100)
    transform: Literal["none", "log", "sqrt"] = "none"
    include_values: bool = False


class Summary(BaseModel):
    n: int
    n_missing: int
    mean: Number
    sd: Number
    min: Number
    q1: Number
    median: Number
    q3: Number
    max: Number


class Histogram(BaseModel):
    edges: list[float]
    counts: list[int]


class GroupDistribution(BaseModel):
    summary: Summary
    histogram: Histogram
    values: list[float] | None


class FeatureTest(BaseModel):
    run_id: str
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
    p_bh: Number
    p_bh_family: Number


class DistributionResponse(BaseModel):
    key: str
    transform: str
    n_dropped: int
    groups: dict[str, GroupDistribution]
    group_test: FeatureTest | None


class MatrixQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    keys: str = Field(min_length=1, max_length=MAX_MATRIX_KEYS * 65)

    def key_list(self) -> list[str]:
        return [key for key in self.keys.split(",") if key]


class MatrixResponse(BaseModel):
    pids: list[str]
    gender: list[str]
    columns: dict[str, list[Number]]
