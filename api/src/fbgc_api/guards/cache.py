"""Cache headers: reads are public and validated by an ETag of the data and the code version.

- GET under /v1 answering 200: `Cache-Control: public, max-age=300, s-maxage=86400,
  stale-while-revalidate=600` and a strong ETag; a matching If-None-Match on a route that exists
  gets 304 (decided before the route runs; an unknown URL still gets its 404).
- The ETag is the SHA-256 of the snapshot fingerprint, the API version and the git commit, a
  deliberate refinement of the spec's `ETag: "<fingerprint>"`: a deploy that changes a response
  shape but not the data must not answer 304 to a browser or a CDN holding the old JSON.
- Everything else (compute POSTs, errors, /healthz, /readyz): `Cache-Control: no-store`. So are
  `/v1/meta` and `/v1/openapi.json`: their values (`loaded_at`, the version, the commit, the
  schema) change without the data fingerprint, so they never get the ETag or a 304.
"""

from __future__ import annotations

import hashlib
from collections.abc import Awaitable, Callable
from functools import lru_cache

from starlette.requests import Request
from starlette.responses import Response

from fbgc_api import __version__
from fbgc_api.guards.routing import matched_route

READ_CACHE = "public, max-age=300, s-maxage=86400, stale-while-revalidate=600"
NO_STORE = "no-store"
READ_PREFIX = "/v1/"
UNCACHED = frozenset({"/v1/meta", "/v1/openapi.json"})


@lru_cache(maxsize=16)
def read_etag(fingerprint: str, version: str, commit: str) -> str:
    digest = hashlib.sha256("\n".join((fingerprint, version, commit)).encode()).hexdigest()
    return f'"{digest}"'


def current_etag(request: Request) -> str | None:
    snapshot = getattr(request.app.state, "snapshot", None)
    settings = getattr(request.app.state, "settings", None)
    if snapshot is None or settings is None:
        return None
    return read_etag(snapshot.fingerprint, __version__, settings.git_commit)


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
