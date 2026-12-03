"""`/v1/meta` (what is being served) and the health probes outside /v1 (never rate-limited)."""

from __future__ import annotations

from typing import Literal, cast

from fastapi import APIRouter, Request
from slowapi import Limiter

from fbgc_api import __version__
from fbgc_api.errors import ERROR_RESPONSES, ApiError
from fbgc_api.guards.rate_limit import exempt
from fbgc_api.routes.deps import SnapshotDep
from fbgc_api.schemas.meta import HealthResponse, MetaResponse, ReadyResponse
from fbgc_api.settings import ApiSettings

router = APIRouter(responses=ERROR_RESPONSES)


@router.get("/v1/meta", response_model=MetaResponse, tags=["meta"])
def meta(request: Request, snapshot: SnapshotDep) -> MetaResponse:
    settings: ApiSettings = request.app.state.settings
    return MetaResponse(
        source=cast(Literal["synthetic", "private"], snapshot.source),  # checked at startup
        fingerprint=snapshot.fingerprint,
        loaded_at=snapshot.loaded_at,
        counts=snapshot.counts,
        api_version=__version__,
        git_commit=settings.git_commit,
    )


@router.get("/healthz", response_model=HealthResponse, tags=["health"])
def healthz() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get("/readyz", response_model=ReadyResponse, tags=["health"])
def readyz(request: Request) -> ReadyResponse:
    snapshot = getattr(request.app.state, "snapshot", None) is not None
    pool = getattr(request.app.state, "pool", None)
    alive = pool is not None and pool.alive()
    if not (snapshot and alive):
        raise ApiError(503, "not_ready", "not ready", {"snapshot": snapshot, "pool": alive})
    return ReadyResponse(status="ready", snapshot=snapshot, pool=alive)


def build(limiter: Limiter, settings: ApiSettings) -> APIRouter:
    exempt(limiter, healthz, readyz)
    return router
