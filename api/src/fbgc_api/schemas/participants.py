"""Participants: coarsened attributes, their values, and the predictions that scored them."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from fbgc_api.schemas.common import Number, OptionalInt

MAX_KEYS = 50


class ParticipantQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=50, ge=1, le=100)
    offset: int = Field(default=0, ge=0)
    wave: int | None = Field(default=None, ge=0, le=99)
    gender: Literal["F", "M"] | None = None
    has_messages: bool | None = None
    has_survey: bool | None = None
    split_2019: Literal["train", "test"] | None = None
    family: str | None = Field(default=None, max_length=64)
    keys: str | None = Field(default=None, max_length=MAX_KEYS * 65)

    @model_validator(mode="after")
    def family_or_keys(self) -> ParticipantQuery:
        if self.family is not None and self.keys is not None:
            raise ValueError("give family or keys, not both")
        if len(self.key_list()) > MAX_KEYS:
            raise ValueError(f"at most {MAX_KEYS} keys")
        return self

    def key_list(self) -> list[str]:
        return [key for key in (self.keys or "").split(",") if key]


class ParticipantItem(BaseModel):
    pid: str
    wave: int
    gender: str
    age_band: str
    relationship: str
    has_messages: bool
    has_survey: bool
    split_2019: str | None
    values: dict[str, Number]


class ParticipantPage(BaseModel):
    items: list[ParticipantItem]
    total: int
    limit: int
    offset: int


class ParticipantPrediction(BaseModel):
    run_id: str
    repeat: int
    fold: OptionalInt
    probability: float


class ParticipantDetail(BaseModel):
    pid: str
    wave: int
    gender: str
    age_band: str
    relationship: str
    has_messages: bool
    has_survey: bool
    split_2019: str | None
    values: dict[str, dict[str, Number]]
    predictions: list[ParticipantPrediction]
