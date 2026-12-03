"""Request bodies of the compute endpoints: bounded, `extra="forbid"`, with examples.

Feature keys and run ids are checked against the snapshot by the route (unknown -> 422 or 404).
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Transform = Literal["none", "log", "sqrt"]
TestName = Literal["auto", "student", "welch", "mann_whitney"]
KEY = Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_]*$")
FeatureKey = Annotated[str, KEY]


class GroupTestRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"feature": "msg_contacts_female_share"}]},
    )

    feature: str = KEY
    transform: Transform = "none"
    test: TestName = "auto"
    resamples: int = Field(default=2000, ge=200, le=2000)


class ThresholdRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [{"run_id": "2026-replication-synthetic-af70be22", "threshold": 0.42}]
        },
    )

    run_id: str = Field(min_length=1, max_length=64)
    threshold: float = Field(ge=0.0, le=1.0)

    @field_validator("threshold")
    @classmethod
    def to_thousandths(cls, value: float) -> float:
        return round(value, 3)


class LogitRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "features": ["msg_contacts_female_share", "msg_chars_mean"],
                    "rows": "all",
                    "cv_folds": 5,
                }
            ]
        },
    )

    features: list[FeatureKey] = Field(min_length=1, max_length=15)
    rows: Literal["all", "train_2019"] = "all"
    cv_folds: int = Field(default=5, ge=0, le=10)

    @field_validator("features")
    @classmethod
    def distinct(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("features must be distinct")
        return value

    @field_validator("cv_folds")
    @classmethod
    def zero_or_three_plus(cls, value: int) -> int:
        if value in (1, 2):
            raise ValueError("cv_folds is 0 (no CV) or between 3 and 10")
        return value
