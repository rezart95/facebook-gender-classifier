"""The guards as `create_app` wires them: order, copied routes, logs without traces or IPs."""

import logging
import sys
from types import SimpleNamespace

import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient
from slowapi import Limiter

from fbgc_api import __version__
from fbgc_api.app import create_app
from fbgc_api.guards.cache import read_etag
from fbgc_api.routes import meta
from fbgc_api.settings import ApiSettings

PID = "P" + "012"
CLIENT_IP = "198.51.100.77"


def probe_routes(limiter: Limiter, settings: ApiSettings) -> APIRouter:
    router = APIRouter()

    @router.get("/v1/probe")
    def probe() -> dict:
        return {"ok": True}

    @router.get("/v1/explode")
    def explode() -> dict:
        raise KeyError(PID)

    return router


def app_client(api_settings: ApiSettings, **overrides: object) -> TestClient:
    settings = api_settings.model_copy(update=overrides)
    return TestClient(create_app(settings, routers=(meta.build, probe_routes)))


def every_log_text(caplog: pytest.LogCaptureFixture) -> list[str]:
    texts = []
    for record in caplog.records:
        texts += [record.getMessage(), record.exc_text or "", str(record.exc_info or "")]
    return texts


def test_a_413_carries_no_store_and_cors(api_settings: ApiSettings) -> None:
    response = app_client(api_settings).post(
        "/v1/probe", content=b"x" * 5000, headers={"Origin": "https://example.org"}
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "body_too_large"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["access-control-allow-origin"] == "https://example.org"


def test_copied_read_routes_share_the_read_bucket(api_settings: ApiSettings) -> None:
    client = app_client(api_settings, rate_limits_enabled=True, read_limit="3/minute")
    assert [client.get("/v1/probe").status_code for _ in range(4)] == [200, 200, 200, 429]
    refused = client.get("/v1/probe")
    assert refused.json()["error"]["code"] == "rate_limited"
    assert refused.headers["cache-control"] == "no-store"
    assert {client.get("/healthz").status_code for _ in range(6)} == {200}


def test_a_429_never_logs_the_client_ip(
    api_settings: ApiSettings, caplog: pytest.LogCaptureFixture
) -> None:
    client = app_client(
        api_settings, rate_limits_enabled=True, read_limit="2/minute", trust_cloudflare=True
    )
    with caplog.at_level(logging.DEBUG):
        codes = [
            client.get("/v1/probe", headers={"CF-Connecting-IP": CLIENT_IP}).status_code
            for _ in range(3)
        ]
    assert codes == [200, 200, 429]
    access = [r.getMessage() for r in caplog.records if r.name == "fbgc_api.access"]
    assert access[-1].startswith("GET /v1/probe 429 ")
    assert not any(CLIENT_IP in text for text in every_log_text(caplog))


def test_an_unhandled_error_leaves_no_trace_in_the_logs(
    api_settings: ApiSettings, caplog: pytest.LogCaptureFixture
) -> None:
    client = app_client(api_settings)  # raise_server_exceptions: a re-raise would fail here
    with caplog.at_level(logging.DEBUG):
        response = client.get("/v1/explode", headers={"Origin": "https://example.org"})
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["access-control-allow-origin"] == "https://example.org"
    texts = every_log_text(caplog)
    assert any("unhandled KeyError" in text for text in texts)
    assert any(text.startswith("GET /v1/explode 500 ") for text in texts)
    for text in texts:
        for leak in (PID, "Traceback", "test_app_guards", "site-packages", ".py"):
            assert leak not in text


def test_uvicorn_never_logs_a_traceback(
    api_settings: ApiSettings, caplog: pytest.LogCaptureFixture
) -> None:
    create_app(api_settings)
    server = logging.getLogger("uvicorn.error")
    with caplog.at_level(logging.DEBUG):
        try:
            raise KeyError(PID)
        except KeyError:
            server.error("Exception in ASGI application\n", exc_info=sys.exc_info())
        server.error('Traceback (most recent call last):\n  File "app.py"\nKeyError: %s', PID)
        server.info("Application startup complete.")
    messages = [r.getMessage() for r in caplog.records if r.name == "uvicorn.error"]
    assert messages[0].startswith("Exception in ASGI application")
    assert messages[2] == "Application startup complete."
    for text in every_log_text(caplog):
        assert PID not in text and "Traceback" not in text and "app.py" not in text


def test_a_matching_etag_on_an_unknown_url_is_not_a_304(api_settings: ApiSettings) -> None:
    client = app_client(api_settings)
    client.app.state.snapshot = SimpleNamespace(fingerprint="abc123")  # type: ignore[attr-defined]
    etag = read_etag("abc123", __version__, api_settings.git_commit)
    assert client.get("/v1/probe").headers["etag"] == etag
    assert client.get("/v1/probe", headers={"If-None-Match": etag}).status_code == 304
    unknown = client.get("/v1/nowhere", headers={"If-None-Match": etag})
    assert unknown.status_code == 404
    assert unknown.headers["cache-control"] == "no-store"
