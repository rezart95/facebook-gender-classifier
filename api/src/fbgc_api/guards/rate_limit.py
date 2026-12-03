"""Rate limits with slowapi (memory storage, one uvicorn worker by design, spec D4).

- Reads: one bucket per client across every undecorated route (slowapi's application limit,
  checked by the middleware), 120/min by default.
- Compute routes carry their own `@limiter.limit(...)`; the middleware leaves them to it, and the
  decorator checks before the job is dispatched to the pool.
- Health routes are exempt. A 429 uses the error envelope and carries Retry-After.
- Client key: `CF-Connecting-IP` only when FBGC_API_TRUST_CLOUDFLARE is true, else the peer.
slowapi logs the client key when a limit is hit, so its logger is raised to ERROR.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from fastapi import FastAPI, Request
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from starlette.responses import Response

from fbgc_api.errors import error_response
from fbgc_api.settings import ApiSettings

CLOUDFLARE_HEADER = "cf-connecting-ip"


def client_key(trust_cloudflare: bool) -> Callable[[Request], str]:
    def key(request: Request) -> str:
        if trust_cloudflare:
            forwarded = request.headers.get(CLOUDFLARE_HEADER, "").strip()
            if forwarded:
                return forwarded
        return request.client.host if request.client else "unknown"

    return key


def build_limiter(settings: ApiSettings) -> Limiter:
    logging.getLogger("slowapi").setLevel(logging.ERROR)
    return Limiter(
        key_func=client_key(settings.trust_cloudflare),
        application_limits=[settings.read_limit],
        headers_enabled=True,
        storage_uri="memory://",
        enabled=settings.rate_limits_enabled,
    )


def rate_limited(request: Request, error: Exception) -> Response:
    """Synchronous on purpose: slowapi's middleware only calls synchronous handlers."""
    assert isinstance(error, RateLimitExceeded)
    response = error_response(
        429, "rate_limited", "too many requests; retry later", {"limit": str(error.detail)}
    )
    limiter: Limiter = request.app.state.limiter
    return limiter._inject_headers(response, request.state.view_rate_limit)  # adds Retry-After


def install_rate_limits(app: FastAPI, settings: ApiSettings) -> Limiter:
    limiter = build_limiter(settings)
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, rate_limited)
    app.add_middleware(SlowAPIMiddleware)
    return limiter


def exempt(limiter: Limiter, *endpoints: Callable[..., object]) -> None:
    """Register endpoints the middleware must never limit (slowapi keys them by name)."""
    for endpoint in endpoints:
        limiter.exempt(endpoint)
