"""The local-only guard also closes a remote websocket (no websocket route exists yet)."""

import asyncio

from fbgc_api.guards.local_clients import LocalClientsOnly


def test_a_remote_websocket_is_closed_before_the_app() -> None:
    called: list[str] = []
    sent: list[dict] = []

    async def app(scope, receive, send) -> None:
        called.append(scope["type"])

    async def receive() -> dict:
        return {"type": "websocket.connect"}

    async def send(message: dict) -> None:
        sent.append(message)

    scope = {"type": "websocket", "client": ("203.0.113.5", 1), "headers": [], "path": "/ws"}
    asyncio.run(LocalClientsOnly(app, "private")(scope, receive, send))
    assert called == [] and sent == [{"type": "websocket.close", "code": 1008}]
