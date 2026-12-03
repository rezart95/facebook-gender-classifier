"""Body limit, cache headers with ETag/304, the request log and CORS, on a tiny app."""

import logging
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.middleware.base import BaseHTTPMiddleware

from fbgc_api import __version__
from fbgc_api.errors import install_error_handlers
from fbgc_api.guards.body_limit import BodyLimitMiddleware
from fbgc_api.guards.cache import READ_CACHE, cache_headers, read_etag
from fbgc_api.guards.cors import install_cors
from fbgc_api.guards.request_log import log_request
from fbgc_api.settings import ApiSettings

ETAG = read_etag("abc123", __version__, "unknown")


def tiny_app() -> FastAPI:
    app = FastAPI()
    install_error_handlers(app)
    settings = ApiSettings(allowed_origins="https://example.org")
    app.state.snapshot, app.state.settings = SimpleNamespace(fingerprint="abc123"), settings
    # Added first = innermost: the body limit's 413 still gets no-store and CORS headers.
    app.add_middleware(BodyLimitMiddleware)
    app.add_middleware(BaseHTTPMiddleware, dispatch=cache_headers)
    install_cors(app, settings)
    app.add_middleware(BaseHTTPMiddleware, dispatch=log_request)

    @app.get("/v1/things/{pid}")
    def thing(pid: str) -> dict:
        return {"pid": pid}

    @app.post("/v1/compute/echo")
    def echo(payload: dict) -> dict:
        return {"size": len(str(payload))}

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    return app


def test_reads_carry_cache_headers_and_answer_304() -> None:
    client = TestClient(tiny_app())
    response = client.get("/v1/things/S001")
    assert response.headers["cache-control"] == READ_CACHE
    assert response.headers["etag"] == ETAG
    again = client.get("/v1/things/S001", headers={"If-None-Match": f'W/{ETAG}, "old"'})
    assert again.status_code == 304 and again.content == b""
    assert client.get("/v1/things/S001", headers={"If-None-Match": '"old"'}).status_code == 200


def test_compute_errors_and_health_are_not_stored() -> None:
    client = TestClient(tiny_app())
    assert client.post("/v1/compute/echo", json={"a": 1}).headers["cache-control"] == "no-store"
    assert client.get("/healthz").headers["cache-control"] == "no-store"
    assert client.get("/v1/nowhere").headers["cache-control"] == "no-store"


def test_a_large_body_is_refused_with_413() -> None:
    client = TestClient(tiny_app())
    response = client.post("/v1/compute/echo", json={"a": "x" * 5000})
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "body_too_large"

    def chunks():
        yield b'{"a": "'
        yield b"x" * 5000
        yield b'"}'

    chunked = client.post(
        "/v1/compute/echo", content=chunks(), headers={"Content-Type": "application/json"}
    )
    assert chunked.status_code == 413
    assert client.post("/v1/compute/echo", json={"a": "x" * 100}).status_code == 200


def test_a_413_still_carries_cors_and_no_store() -> None:
    """The body limit is the innermost guard, so its 413 passes through cache and CORS."""
    origin = {"Origin": "https://example.org"}
    response = TestClient(tiny_app()).post(
        "/v1/compute/echo", json={"a": "x" * 5000}, headers=origin
    )
    assert response.status_code == 413
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["access-control-allow-origin"] == "https://example.org"


def test_the_log_line_has_the_template_not_the_pid(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="fbgc_api.access"):
        TestClient(tiny_app()).get("/v1/things/S042?secret=1")
    lines = [record.getMessage() for record in caplog.records if record.name == "fbgc_api.access"]
    assert len(lines) == 1
    assert lines[0].startswith("GET /v1/things/{pid} 200 ")
    assert "S042" not in lines[0] and "secret" not in lines[0]


def test_cors_allows_the_configured_origin_only() -> None:
    client = TestClient(tiny_app())
    preflight = {
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    }
    allowed = client.options(
        "/v1/compute/echo", headers={"Origin": "https://example.org", **preflight}
    )
    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "https://example.org"
    assert "access-control-allow-credentials" not in allowed.headers
    foreign = client.options(
        "/v1/compute/echo", headers={"Origin": "https://evil.example", **preflight}
    )
    assert foreign.status_code == 400
    assert "access-control-allow-origin" not in foreign.headers
    simple = client.get("/v1/things/S001", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in simple.headers
