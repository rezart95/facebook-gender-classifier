"""Every non-2xx answer uses the envelope; validation errors never echo the input."""

from typing import Annotated, Literal

from fastapi import FastAPI, Query
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict

from fbgc_api.errors import ApiError, install_error_handlers


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transform: Literal["none", "log"]


def tiny_app() -> FastAPI:
    app = FastAPI()
    install_error_handlers(app)

    @app.get("/refuse")
    def refuse() -> dict:
        raise ApiError(422, "not_testable", "too few values", {"n_m": 2})

    @app.get("/boom")
    def boom() -> dict:
        raise RuntimeError("S123 should never reach the client")

    @app.get("/limited")
    def limited(limit: Annotated[int, Query(ge=1, le=100)] = 50) -> dict:
        return {"limit": limit}

    @app.post("/body")
    def body(payload: Body) -> dict:
        return payload.model_dump()

    return app


def test_api_error_uses_the_envelope() -> None:
    response = TestClient(tiny_app()).get("/refuse")
    assert response.status_code == 422
    assert response.json() == {
        "error": {"code": "not_testable", "message": "too few values", "details": {"n_m": 2}}
    }


def test_unknown_route_is_not_found() -> None:
    response = TestClient(tiny_app()).get("/nowhere")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_wrong_method_is_enveloped() -> None:
    response = TestClient(tiny_app()).post("/refuse")
    assert response.status_code == 405
    assert response.json()["error"]["code"] == "method_not_allowed"


def test_validation_error_does_not_echo_the_input() -> None:
    client = TestClient(tiny_app())
    response = client.post("/body", json={"transform": "secret-input", "extra": "other-secret"})
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "invalid_request"
    assert {tuple(item["loc"]) for item in error["details"]} == {
        ("body", "transform"),
        ("body", "extra"),
    }
    assert "secret" not in response.text
    assert client.get("/limited?limit=1000").json()["error"]["code"] == "invalid_request"


def test_unexpected_exception_is_internal_without_a_trace() -> None:
    response = TestClient(tiny_app(), raise_server_exceptions=False).get("/boom")
    assert response.status_code == 500
    assert response.json() == {
        "error": {"code": "internal", "message": "internal error", "details": None}
    }
    assert "S123" not in response.text
