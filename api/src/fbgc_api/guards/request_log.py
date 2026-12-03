"""One log line per request: method, route template, status, duration.

No client IP, no query string, no body and no pid: the route template (`/v1/participants/{pid}`)
is logged, never the concrete path; a guard that answers before routing (a 304, a 429) still
logs the template of the route the request would have reached. Never `exc_info` or an exception
message either: the line is written from `finally`, so an exception still propagates to the 500
handler untouched. Uvicorn's own access log is switched off (--no-access-log) and its logger
drops every record anyway (`guards.unhandled.DropAll`).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable

from starlette.requests import Request
from starlette.responses import Response

from fbgc_api.guards.routing import matched_route

LOGGER = logging.getLogger("fbgc_api.access")
UNMATCHED = "<unmatched>"


def route_template(request: Request) -> str:
    route = request.scope.get("route") or matched_route(request.scope)
    return str(getattr(route, "path", UNMATCHED))


async def log_request(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    started = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        elapsed = (time.perf_counter() - started) * 1000
        LOGGER.info("%s %s %d %.1fms", request.method, route_template(request), status, elapsed)
