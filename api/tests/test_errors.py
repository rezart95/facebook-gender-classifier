"""Every non-2xx answer uses the envelope; validation errors never echo the input."""

import logging
from typing import Annotated, Literal

import pytest
from fastapi import FastAPI, Query
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict

from fbgc_api.errors import ApiError, install_error_handlers

SECRET_KEY = "api-key-" + "sk-live-0042"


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

    @app.get("/lookup")
    def lookup() -> dict:
        raise KeyError("P" + "012")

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
    response = client.post("/body", json={"transform": "secret-input", SECRET_KEY: "other-secret"})
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "invalid_request"
    assert {(tuple(item["loc"]), item["type"]) for item in error["details"]} == {
        (("body", "transform"), "literal_error"),
        (("body",), "extra_forbidden"),
    }
    assert "secret" not in response.text
    assert SECRET_KEY not in response.text
    assert client.get("/limited?limit=1000").json()["error"]["code"] == "invalid_request"


def test_unexpected_exception_is_internal_without_a_trace() -> None:
    response = TestClient(tiny_app(), raise_server_exceptions=False).get("/boom")
    assert response.status_code == 500
    assert response.json() == {
        "error": {"code": "internal", "message": "internal error", "details": None}
    }
    assert "S123" not in response.text


def test_unexpected_exception_log_has_the_class_only(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    response = TestClient(tiny_app(), raise_server_exceptions=False).get("/lookup")
    assert response.status_code == 500
    pid = "P" + "012"
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == [
        "unhandled KeyError"
    ]
    for record in caplog.records:
        assert record.exc_info is None
        assert record.exc_text is None
    for forbidden in (pid, "Traceback", "test_errors", "site-packages"):
        assert forbidden not in caplog.text
        assert forbidden not in response.text


def test_server_error_middleware_reraises_after_the_handler() -> None:
    # Starlette sends the 500 and then re-raises: the server logs that traceback, not this app.
    with pytest.raises(KeyError):
        TestClient(tiny_app()).get("/lookup")
