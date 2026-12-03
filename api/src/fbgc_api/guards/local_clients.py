"""Before the launch gate a private snapshot is served to this machine only (parent rule 10).

When FBGC_API_DATA_SOURCE is `private` (or a private snapshot is loaded), every request is
refused with 403 `local_only` unless its client is a loopback address (127.0.0.0/8 or ::1) and
it carries no proxy header (PROXY_HEADERS: `cf-connecting-ip`, `x-forwarded-for`, `via`, ...): a
reverse proxy or a tunnel on this machine connects from loopback but names the real client in
such a header. Synthetic snapshots are unaffected. The startup side (no `trust_cloudflare`, local
CORS origins only) is `check_private_clients` in `snapshot/guards.py`. Part 4 replaces both with
the owner's launch-gate flag.
"""

from __future__ import annotations

import ipaddress

from starlette.types import ASGIApp, Receive, Scope, Send

from fbgc_api.errors import error_response

PROXY_HEADERS = frozenset(
    {
        b"cf-connecting-ip",
        b"x-forwarded-for",
        b"forwarded",
        b"x-real-ip",
        b"x-forwarded-host",
        b"x-forwarded-proto",
        b"via",
        b"true-client-ip",
        b"x-client-ip",
    }
)
MESSAGE = "private data is served to local clients only before launch"


def is_loopback(host: object) -> bool:
    try:
        return isinstance(host, str) and ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def is_local_request(scope: Scope) -> bool:
    client = scope.get("client")
    names = {name.lower() for name, _ in scope.get("headers", ())}
    return bool(client) and is_loopback(client[0]) and not PROXY_HEADERS & names


class LocalClientsOnly:
    def __init__(self, app: ASGIApp, data_source: str) -> None:
        self.app = app
        self.data_source = data_source

    def serves_private(self, scope: Scope) -> bool:
        snapshot = getattr(getattr(scope.get("app"), "state", None), "snapshot", None)
        return self.data_source == "private" or getattr(snapshot, "source", None) == "private"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        kind = scope["type"]
        guarded = kind in ("http", "websocket") and self.serves_private(scope)
        if guarded and not is_local_request(scope):
            if kind == "websocket":  # policy violation, before the app sees the socket
                await send({"type": "websocket.close", "code": 1008})
                return
            headers = {"Cache-Control": "no-store"}
            refusal = error_response(403, "local_only", MESSAGE, headers=headers)
            await refusal(scope, receive, send)
            return
        await self.app(scope, receive, send)
