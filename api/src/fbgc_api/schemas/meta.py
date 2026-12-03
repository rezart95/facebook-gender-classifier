"""Responses of /v1/meta, /healthz and /readyz."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class MetaResponse(BaseModel):
    source: Literal["synthetic", "private"]
    fingerprint: str
    loaded_at: datetime
    counts: dict[str, int]
    api_version: str
    git_commit: str


class HealthResponse(BaseModel):
    status: Literal["ok"]


class ReadyResponse(BaseModel):
    status: Literal["ready"]
    snapshot: bool
    pool: bool
