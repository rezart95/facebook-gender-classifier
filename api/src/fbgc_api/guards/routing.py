"""The app route a request would reach, for guards that answer before routing (304, 429)."""

from __future__ import annotations

from starlette.routing import BaseRoute, Match
from starlette.types import Scope


def matched_route(scope: Scope) -> BaseRoute | None:
    router = getattr(scope.get("app"), "router", None)
    for route in getattr(router, "routes", ()):
        if route.matches(scope)[0] is Match.FULL:
            return route
    return None
