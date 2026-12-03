"""Cache headers: reads are public and validated by an ETag of the snapshot fingerprint.

- GET under /v1 answering 200: `Cache-Control: public, max-age=300, s-maxage=86400,
  stale-while-revalidate=600` and `ETag: "<fingerprint>"`; a matching If-None-Match on a route
  that exists gets 304 (decided before the route runs; an unknown URL still gets its 404).
- Everything else (compute POSTs, errors, /healthz, /readyz): `Cache-Control: no-store`. So are
  `/v1/meta` and `/v1/openapi.json`: their values (`loaded_at`, the version, the commit, the
  schema) change without the data fingerprint, so they never get the ETag or a 304.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from starlette.requests import Request
from starlette.responses import Response

from fbgc_api.guards.routing import matched_route

READ_CACHE = "public, max-age=300, s-maxage=86400, stale-while-revalidate=600"
NO_STORE = "no-store"
READ_PREFIX = "/v1/"
UNCACHED = frozenset({"/v1/meta", "/v1/openapi.json"})


def current_etag(request: Request) -> str | None:
    snapshot = getattr(request.app.state, "snapshot", None)
    return None if snapshot is None else f'"{snapshot.fingerprint}"'


def matches(header: str | None, etag: str) -> bool:
    if header is None:
        return False
    candidates = {item.strip().removeprefix("W/") for item in header.split(",")}
    return etag in candidates or "*" in candidates


async def cache_headers(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    path = request.url.path
    is_read = request.method == "GET" and path.startswith(READ_PREFIX) and path not in UNCACHED
    etag = current_etag(request) if is_read else None
    header = request.headers.get("if-none-match")
    if etag is not None and matches(header, etag) and matched_route(request.scope) is not None:
        return Response(status_code=304, headers={"ETag": etag, "Cache-Control": READ_CACHE})
    response = await call_next(request)
    if etag is not None and response.status_code == 200:
        response.headers["Cache-Control"] = READ_CACHE
        response.headers["ETag"] = etag
    else:
        response.headers["Cache-Control"] = NO_STORE
    return response
