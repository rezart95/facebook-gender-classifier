"""The read ETag hashes the data fingerprint with the API version and the git commit, so a deploy
that changes response shapes on the same data invalidates every cached read.
"""

import re
from types import SimpleNamespace

from fastapi import APIRouter
from fastapi.testclient import TestClient
from slowapi import Limiter

from fbgc_api import __version__
from fbgc_api.app import create_app
from fbgc_api.guards.cache import read_etag
from fbgc_api.settings import ApiSettings

FINGERPRINT = "f" * 64


def probe_routes(limiter: Limiter, settings: ApiSettings) -> APIRouter:
    router = APIRouter()

    @router.get("/v1/probe")
    def probe() -> dict:
        return {"ok": True}

    return router


def client_at(api_settings: ApiSettings, commit: str) -> TestClient:
    settings = api_settings.model_copy(update={"git_commit": commit})
    client = TestClient(create_app(settings, routers=(probe_routes,)))
    client.app.state.snapshot = SimpleNamespace(fingerprint=FINGERPRINT)  # type: ignore[attr-defined]
    return client


def test_the_etag_depends_on_the_data_the_version_and_the_commit() -> None:
    etag = read_etag(FINGERPRINT, "0.1.0", "abc")
    assert re.fullmatch(r'"[0-9a-f]{64}"', etag)
    assert etag == read_etag(FINGERPRINT, "0.1.0", "abc")
    assert etag != f'"{FINGERPRINT}"'
    assert etag != read_etag(FINGERPRINT, "0.1.0", "abd")
    assert etag != read_etag(FINGERPRINT, "0.2.0", "abc")
    assert etag != read_etag("e" * 64, "0.1.0", "abc")


def test_a_new_commit_on_the_same_data_gets_a_new_etag(api_settings: ApiSettings) -> None:
    old, new = client_at(api_settings, "commit-one"), client_at(api_settings, "commit-two")
    old_etag = old.get("/v1/probe").headers["etag"]
    new_etag = new.get("/v1/probe").headers["etag"]
    assert old_etag == read_etag(FINGERPRINT, __version__, "commit-one")
    assert new_etag == read_etag(FINGERPRINT, __version__, "commit-two")
    assert old_etag != new_etag
    assert new.get("/v1/probe", headers={"If-None-Match": old_etag}).status_code == 200
    assert new.get("/v1/probe", headers={"If-None-Match": new_etag}).status_code == 304
