"""Rate limits: one read bucket per client, per-route compute limits, exempt health, 429s."""

from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.testclient import TestClient
from slowapi import Limiter

from fbgc_api.errors import install_error_handlers
from fbgc_api.guards.rate_limit import client_key, exempt, install_rate_limits
from fbgc_api.settings import ApiSettings


def healthz() -> dict:
    return {"status": "ok"}


def compute_router(limiter: Limiter) -> APIRouter:
    router = APIRouter()

    @router.post("/v1/compute/echo")
    @limiter.limit("2/minute")
    async def echo(request: Request, response: Response) -> dict:
        return {"ok": True}

    return router


def tiny_app(**overrides: object) -> FastAPI:
    settings = ApiSettings.model_validate({"read_limit": "3/minute", **overrides})
    app = FastAPI()
    install_error_handlers(app)
    limiter = install_rate_limits(app, settings)
    exempt(limiter, healthz)
    app.add_api_route("/healthz", healthz)
    app.add_api_route("/v1/a", lambda: {"a": 1})
    app.add_api_route("/v1/b/{pid}", lambda pid: {"b": pid})
    app.include_router(compute_router(limiter))
    return app


def test_reads_share_one_bucket_per_client() -> None:
    client = TestClient(tiny_app())
    assert [client.get(path).status_code for path in ("/v1/a", "/v1/b/S001", "/v1/b/S002")] == [
        200,
        200,
        200,
    ]
    refused = client.get("/v1/a")
    assert refused.status_code == 429
    assert refused.json()["error"]["code"] == "rate_limited"
    assert int(refused.headers["retry-after"]) >= 0
    assert refused.headers["x-ratelimit-limit"] == "3"


def test_compute_routes_have_their_own_limit() -> None:
    client = TestClient(tiny_app())
    for _ in range(3):
        client.get("/v1/a")
    assert client.post("/v1/compute/echo").status_code == 200
    assert client.post("/v1/compute/echo").status_code == 200
    refused = client.post("/v1/compute/echo")
    assert refused.status_code == 429
    assert "retry-after" in refused.headers


def test_health_is_exempt() -> None:
    client = TestClient(tiny_app())
    assert {client.get("/healthz").status_code for _ in range(10)} == {200}


def test_limits_can_be_switched_off() -> None:
    client = TestClient(tiny_app(rate_limits_enabled=False))
    assert {client.get("/v1/a").status_code for _ in range(10)} == {200}


def test_the_client_key_trusts_cloudflare_only_behind_the_flag() -> None:
    scope = {
        "type": "http",
        "headers": [(b"cf-connecting-ip", b"203.0.113.7")],
        "client": ("10.0.0.2", 5000),
    }
    request = Request(scope)
    assert client_key(trust_cloudflare=False)(request) == "10.0.0.2"
    assert client_key(trust_cloudflare=True)(request) == "203.0.113.7"
    bare = Request({"type": "http", "headers": [], "client": ("10.0.0.2", 5000)})
    assert client_key(trust_cloudflare=True)(bare) == "10.0.0.2"


def test_the_middleware_sees_only_routes_added_to_the_app_directly() -> None:
    """Canary for the FastAPI 0.165 trap: an included router is one route with no endpoint.

    The reads of `tiny_app` are direct routes, so the 429s above prove the limit applies. Reads
    behind `include_router` are silently unlimited; if this test fails, FastAPI or slowapi
    changed and routes may go back through routers.
    """
    app = FastAPI()
    install_rate_limits(app, ApiSettings.model_validate({"read_limit": "2/minute"}))
    router = APIRouter()
    router.add_api_route("/v1/a", lambda: {"a": 1})
    app.include_router(router)
    assert {TestClient(app).get("/v1/a").status_code for _ in range(5)} == {200}
    routes = tiny_app().routes
    direct = {getattr(route, "path", None) for route in routes if hasattr(route, "endpoint")}
    assert {"/v1/a", "/v1/b/{pid}"} <= direct
