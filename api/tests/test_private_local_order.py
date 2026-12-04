"""The local-only guard answers first: before the cache's 304, before the rate limit, and for
a private snapshot named only by the loaded snapshot (synthetic settings). Fake snapshots stand in
for the database: the guard and the ETag read only `source` and `fingerprint`.
"""

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient
from slowapi import Limiter

from fbgc_api import __version__
from fbgc_api.app import create_app
from fbgc_api.guards.cache import read_etag
from fbgc_api.guards.local_clients import LocalClientsOnly, is_local_request
from fbgc_api.settings import ApiSettings

LOOPBACK = ("127.0.0.1", 50000)
REMOTE = ("203.0.113.5", 50000)
FINGERPRINT = "f" * 64


def probe_routes(limiter: Limiter, settings: ApiSettings) -> APIRouter:
    router = APIRouter()

    @router.get("/v1/probe")
    def probe() -> dict:
        return {"ok": True}

    return router


def app_with(settings: ApiSettings, source: str):
    app = create_app(settings, routers=(probe_routes,))
    app.state.snapshot = SimpleNamespace(fingerprint=FINGERPRINT, source=source)
    return app


def live_etag(settings: ApiSettings) -> str:
    return read_etag(FINGERPRINT, __version__, settings.git_commit)


def test_a_remote_client_with_the_live_etag_gets_403_not_304(api_settings: ApiSettings) -> None:
    settings = api_settings.model_copy(update={"data_source": "private"})
    app, headers = app_with(settings, "private"), {"If-None-Match": live_etag(settings)}
    assert TestClient(app, client=LOOPBACK).get("/v1/probe", headers=headers).status_code == 304
    refused = TestClient(app, client=REMOTE).get("/v1/probe", headers=headers)
    assert refused.status_code == 403 and refused.json()["error"]["code"] == "local_only"
    assert "etag" not in refused.headers


def test_a_remote_client_gets_403_not_429_after_loopback_used_the_limit(
    api_settings: ApiSettings,
) -> None:
    limits = {"data_source": "private", "rate_limits_enabled": True, "read_limit": "1/minute"}
    app = app_with(api_settings.model_copy(update=limits), "private")
    assert [TestClient(app, client=LOOPBACK).get("/v1/probe").status_code for _ in range(2)] == [
        200,
        429,
    ]
    remote = TestClient(app, client=REMOTE)
    assert [remote.get("/v1/probe").status_code for _ in range(3)] == [403, 403, 403]


def test_the_loaded_snapshot_alone_makes_a_synthetic_setting_local_only(
    api_settings: ApiSettings,
) -> None:
    assert api_settings.data_source == "synthetic"
    private = app_with(api_settings, "private")
    assert TestClient(private, client=REMOTE).get("/v1/probe").status_code == 403
    assert TestClient(private, client=LOOPBACK).get("/v1/probe").status_code == 200
    synthetic = app_with(api_settings, "synthetic")
    assert TestClient(synthetic, client=REMOTE).get("/v1/probe").status_code == 200


def test_an_empty_proxy_header_still_marks_the_request_proxied(api_settings: ApiSettings) -> None:
    settings = api_settings.model_copy(update={"data_source": "private"})
    client = TestClient(app_with(settings, "private"), client=LOOPBACK)
    assert client.get("/v1/probe").status_code == 200
    assert client.get("/v1/probe", headers={"x-forwarded-for": ""}).status_code == 403


@pytest.mark.parametrize(
    ("scope", "local"),
    [
        ({"client": ("127.0.0.1", 1), "headers": []}, True),
        ({"client": ("127.0.0.1", 1), "headers": [(b"CF-Connecting-IP", b"203.0.113.5")]}, False),
        ({"client": ("127.0.0.1", 1), "headers": [(b"X-Forwarded-For", b"")]}, False),
        ({"client": None, "headers": []}, False),
        ({"headers": []}, False),
        ({"client": ("not-an-ip", 1), "headers": []}, False),
        ({"client": ("::ffff:203.0.113.5", 1), "headers": []}, False),
    ],
)
def test_is_local_request_cases(scope: dict, local: bool) -> None:
    assert is_local_request(scope) is local


def test_a_request_without_a_client_is_refused_before_the_app() -> None:
    called: list[str] = []
    sent: list[dict] = []

    async def app(scope, receive, send) -> None:
        called.append(scope["type"])

    async def receive() -> dict:
        return {"type": "http.request", "body": b""}

    async def send(message: dict) -> None:
        sent.append(message)

    scope = {"type": "http", "client": None, "headers": [], "path": "/v1/meta", "method": "GET"}
    asyncio.run(LocalClientsOnly(app, "private")(scope, receive, send))
    assert called == [] and sent[0]["status"] == 403
