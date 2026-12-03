"""Every router the app serves, as factories of (limiter, settings)."""

from __future__ import annotations

from collections.abc import Callable

from fastapi import APIRouter
from slowapi import Limiter

from fbgc_api.routes import catalogue, compute, features, meta, participants, run_tables, runs
from fbgc_api.settings import ApiSettings

RouterFactory = Callable[[Limiter, ApiSettings], APIRouter]

ROUTERS: tuple[RouterFactory, ...] = (
    meta.build,
    catalogue.build,
    participants.build,
    features.build,
    runs.build,
    run_tables.build,
    compute.build,
)
