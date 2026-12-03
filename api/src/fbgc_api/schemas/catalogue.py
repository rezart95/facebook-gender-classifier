"""The feature catalogue and the fake-profile traces."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Origin = Literal["2019", "fixed", "new", "survey"]


class CatalogueQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    family: str | None = Field(default=None, max_length=64)
    origin: Origin | None = None


class CatalogueItem(BaseModel):
    key: str
    family: str
    origin: str
    unit: str
    dtype: str
    description_en: str
    description_it: str
    legacy_name: str | None
    display_order: int


class FamilySummary(BaseModel):
    name: str
    origin: str
    n: int


class CatalogueResponse(BaseModel):
    items: list[CatalogueItem]
    families: list[FamilySummary]


class TraceItem(BaseModel):
    trace_id: str
    profile_label: str


class TraceDetail(BaseModel):
    trace_id: str
    profile_label: str
    fake: Literal[True] = True
    stages: list[dict[str, Any]]
