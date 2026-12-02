"""CORS: only the configured origins, GET/POST/OPTIONS, the Content-Type header, no credentials."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from fbgc_api.settings import ApiSettings

METHODS = ["GET", "POST", "OPTIONS"]
HEADERS = ["Content-Type"]


def install_cors(app: FastAPI, settings: ApiSettings) -> None:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.origins(),
        allow_methods=METHODS,
        allow_headers=HEADERS,
        allow_credentials=False,
        max_age=600,
    )
