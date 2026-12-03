"""One error envelope for every non-2xx answer: {"error": {"code", "message", "details"}}.

Messages are English; the site translates by `code`. A validation error lists Pydantic's
`loc`, `msg` and `type` only, never the input (a key the client chose is dropped from `loc`). An
unexpected exception becomes a 500 with code `internal` and no stack trace; the log carries the
exception class name only, no message and no traceback.

Starlette's `ServerErrorMiddleware` sends this handler's response and then re-raises the exception,
so the server (uvicorn: "Exception in ASGI application") logs the traceback itself. The app factory
must catch unexpected exceptions inside that middleware (or filter that logger) to keep it out of
the logs.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, cast

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

LOGGER = logging.getLogger("fbgc_api.errors")
HTTP_CODES = {404: "not_found", 405: "method_not_allowed", 413: "body_too_large"}


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: Any = None


class ErrorEnvelope(BaseModel):
    error: ErrorDetail


ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    status: {"model": ErrorEnvelope, "description": description}
    for status, description in (
        (404, "not_found or table_absent"),
        (422, "invalid_request or a refusal code"),
        (429, "rate_limited (with Retry-After)"),
        (503, "snapshot_not_ready or compute_busy"),
    )
}


class ApiError(Exception):
    """An answer the API gives on purpose: a status, a stable code and an English message."""

    def __init__(self, status: int, code: str, message: str, details: Any = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.details = details


def error_response(
    status: int,
    code: str,
    message: str,
    details: Any = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    body = ErrorEnvelope(error=ErrorDetail(code=code, message=message, details=details))
    return JSONResponse(body.model_dump(mode="json"), status_code=status, headers=headers)


def not_found(what: str) -> ApiError:
    return ApiError(404, "not_found", f"{what} not found")


def safe_loc(item: Mapping[str, Any]) -> list[Any]:
    """Pydantic's `loc`; for `extra_forbidden` its last element is a client-chosen key: drop it."""
    loc = list(item.get("loc", ()))
    return loc[:-1] if item.get("type") == "extra_forbidden" else loc


async def api_error_handler(request: Request, error: Exception) -> JSONResponse:
    error = cast(ApiError, error)
    return error_response(error.status, error.code, error.message, error.details)


async def http_error_handler(request: Request, error: Exception) -> JSONResponse:
    error = cast(StarletteHTTPException, error)
    code = HTTP_CODES.get(error.status_code, "http_error")
    message = error.detail if isinstance(error.detail, str) else code.replace("_", " ")
    return error_response(error.status_code, code, message, headers=error.headers)


async def validation_error_handler(request: Request, error: Exception) -> JSONResponse:
    error = cast(RequestValidationError, error)
    details = [
        {"loc": safe_loc(item), "msg": item.get("msg", ""), "type": item.get("type")}
        for item in error.errors()
    ]
    return error_response(422, "invalid_request", "the request is not valid", details)


async def internal_error_handler(request: Request, error: Exception) -> JSONResponse:
    # The class name only: the message can hold a pid, the traceback holds file paths.
    LOGGER.error("unhandled %s", type(error).__name__)
    return error_response(500, "internal", "internal error")


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ApiError, api_error_handler)
    app.add_exception_handler(StarletteHTTPException, http_error_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(Exception, internal_error_handler)
