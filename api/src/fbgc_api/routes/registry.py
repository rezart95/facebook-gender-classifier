"""Every router the app serves, as factories of (limiter, settings)."""

from __future__ import annotations

from collections.abc import Callable

from fastapi import APIRouter
from slowapi import Limiter

from fbgc_api.routes import meta
from fbgc_api.settings import ApiSettings

RouterFactory = Callable[[Limiter, ApiSettings], APIRouter]

ROUTERS: tuple[RouterFactory, ...] = (meta.build,)
