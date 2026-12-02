"""Cache headers: reads are public and validated by an ETag of the snapshot fingerprint.

- GET under /v1 answering 200: `Cache-Control: public, max-age=300, s-maxage=86400,
  stale-while-revalidate=600` and `ETag: "<fingerprint>"`; a matching If-None-Match gets 304.
- Everything else (compute POSTs, errors, /healthz, /readyz): `Cache-Control: no-store`.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from starlette.requests import Request
from starlette.responses import Response

READ_CACHE = "public, max-age=300, s-maxage=86400, stale-while-revalidate=600"
NO_STORE = "no-store"
READ_PREFIX = "/v1/"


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
    is_read = request.method == "GET" and request.url.path.startswith(READ_PREFIX)
    etag = current_etag(request) if is_read else None
    if etag is not None and matches(request.headers.get("if-none-match"), etag):
        return Response(status_code=304, headers={"ETag": etag, "Cache-Control": READ_CACHE})
    response = await call_next(request)
    if etag is not None and response.status_code == 200:
        response.headers["Cache-Control"] = READ_CACHE
        response.headers["ETag"] = etag
    else:
        response.headers["Cache-Control"] = NO_STORE
    return response
