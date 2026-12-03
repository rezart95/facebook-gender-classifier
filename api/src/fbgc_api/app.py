"""`create_app(settings)`: the FastAPI app with its lifespan, guards, error envelope and routes.

Run with `uvicorn fbgc_api.app:create_app --factory --workers 1 --no-access-log --log-config
api/logging.json` (one log line per request; uvicorn's access line is dropped). Middleware,
outermost first: request log, the local-clients check for a private snapshot (the outermost
check: a refused request reaches nothing else), CORS, cache headers, rate limits, body limit,
then the catch for unhandled exceptions, right outside the routes. So a 413, a 429 or a 500
still carries `Cache-Control: no-store` and the CORS headers, and every answer gets one log line.
"""

from __future__ import annotations

from collections.abc import Sequence

from fastapi import APIRouter, FastAPI
from starlette.middleware.base import BaseHTTPMiddleware

from fbgc_api import __version__
from fbgc_api.errors import install_error_handlers
from fbgc_api.guards.body_limit import BodyLimitMiddleware
from fbgc_api.guards.cache import cache_headers
from fbgc_api.guards.cors import install_cors
from fbgc_api.guards.local_clients import LocalClientsOnly
from fbgc_api.guards.rate_limit import install_rate_limits
from fbgc_api.guards.request_log import log_request
from fbgc_api.guards.unhandled import CatchUnhandled, install_no_traceback
from fbgc_api.lifespan import lifespan
from fbgc_api.routes.registry import ROUTERS, RouterFactory
from fbgc_api.settings import ApiSettings

DESCRIPTION = (
    "Read-only API over the pseudonymous facebook-gender-classifier database: participants "
    "(S-IDs before the launch gate), feature values, model results and fake-profile traces, "
    "plus three live computations. `/v1/meta` says whether the data are synthetic."
)


def create_app(
    settings: ApiSettings | None = None, routers: Sequence[RouterFactory] | None = None
) -> FastAPI:
    settings = settings if settings is not None else ApiSettings()
    install_no_traceback()
    app = FastAPI(
        title="facebook-gender-classifier API",
        version=__version__,
        description=DESCRIPTION,
        openapi_url="/v1/openapi.json",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )
    app.state.settings, app.state.snapshot, app.state.pool = settings, None, None
    install_error_handlers(app)
    # Added first = innermost.
    app.add_middleware(CatchUnhandled)
    app.add_middleware(BodyLimitMiddleware)
    limiter = install_rate_limits(app, settings)
    app.add_middleware(BaseHTTPMiddleware, dispatch=cache_headers)
    install_cors(app, settings)
    app.add_middleware(LocalClientsOnly, data_source=settings.data_source)
    app.add_middleware(BaseHTTPMiddleware, dispatch=log_request)
    for factory in ROUTERS if routers is None else routers:
        add_routes(app, factory(limiter, settings))
    return app


def add_routes(app: FastAPI, router: APIRouter) -> None:
    """Add the router's routes to the app itself, not as one included router: FastAPI wraps an
    included router in a single route, and slowapi's middleware must see each endpoint."""
    app.router.routes.extend(router.routes)
