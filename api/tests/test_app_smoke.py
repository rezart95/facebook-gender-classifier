"""The full app: every read route answers with cache headers, and the guards hold end to end."""

import pytest
from fastapi.testclient import TestClient

from fbgc_api import __version__
from fbgc_api.app import create_app
from fbgc_api.guards.cache import read_etag
from fbgc_api.settings import ApiSettings

KEY = "msg_contacts_female_share"
UNCACHED = ("/v1/meta", "/v1/openapi.json")  # their values change without the fingerprint


def read_paths(client: TestClient) -> list[str]:
    snapshot = client.app.state.snapshot  # type: ignore[attr-defined]
    replication = next(r for r in snapshot.runs if r.startswith("2026-replication"))
    group = next(r for r in snapshot.runs if "-group_tests-" in r)
    nested_tables = {"calibration", "importance", "permutation"}
    nested = next(  # several nested_cv runs; not every one has a permutation table
        r for r, t in snapshot.runs.items() if "-nested_cv-" in r and nested_tables <= set(t.has())
    )
    return [
        "/v1/catalogue",
        "/v1/participants",
        "/v1/participants/S001",
        f"/v1/features/{KEY}/distribution",
        f"/v1/features/matrix?keys={KEY}",
        "/v1/runs",
        f"/v1/runs/{replication}",
        *(f"/v1/runs/{replication}/{t}" for t in ("metrics", "coefficients", "stepwise")),
        f"/v1/runs/{replication}/thresholds",
        f"/v1/runs/{group}/group-tests",
        f"/v1/runs/{group}/correlations",
        *(f"/v1/runs/{nested}/{t}" for t in sorted(nested_tables)),
        "/v1/traces",
        "/v1/traces/trace-fake-01",
    ]


@pytest.fixture(scope="module")
def client(api_settings: ApiSettings):
    with TestClient(create_app(api_settings)) as started:
        yield started


def fingerprint_etag(client: TestClient) -> str:
    state = client.app.state  # type: ignore[attr-defined]
    return read_etag(state.snapshot.fingerprint, __version__, state.settings.git_commit)


def test_every_read_route_answers_with_an_etag(client: TestClient) -> None:
    etag = fingerprint_etag(client)
    for path in read_paths(client):
        response = client.get(path)
        assert response.status_code == 200, (path, response.text[:200])
        assert response.headers["etag"] == etag, path
        assert client.get(path, headers={"If-None-Match": etag}).status_code == 304, path


def test_meta_and_the_schema_are_never_cached(client: TestClient) -> None:
    for path in UNCACHED:
        for header in ({}, {"If-None-Match": fingerprint_etag(client)}, {"If-None-Match": "*"}):
            response = client.get(path, headers=header)
            assert response.status_code == 200, (path, header)
            assert response.headers["cache-control"] == "no-store", path
            assert "etag" not in response.headers, path


def test_docs_and_the_schema_are_public(client: TestClient) -> None:
    assert client.get("/v1/openapi.json").json()["info"]["version"] == "0.1.0"
    assert client.get("/docs").status_code == 200
    assert client.get("/redoc").status_code == 200


def test_cors_and_body_limit_through_the_whole_stack(client: TestClient) -> None:
    preflight = {
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    }
    allowed = client.options(
        "/v1/compute/logit", headers={"Origin": "https://example.org", **preflight}
    )
    assert allowed.headers["access-control-allow-origin"] == "https://example.org"
    foreign = client.options(
        "/v1/compute/logit", headers={"Origin": "https://evil.example", **preflight}
    )
    assert "access-control-allow-origin" not in foreign.headers
    big = client.post("/v1/compute/logit", json={"features": ["x" * 5000]})
    assert big.status_code == 413 and big.json()["error"]["code"] == "body_too_large"


def test_rate_limits_through_the_whole_stack(client: TestClient, api_settings: ApiSettings) -> None:
    old_etag = fingerprint_etag(client)
    limited = api_settings.model_copy(
        update={
            "rate_limits_enabled": True,
            "read_limit": "3/minute",
            "logit_limit": "1/minute",
            "git_commit": "a-newer-commit",
        }
    )
    with TestClient(create_app(limited)) as fresh:
        # A new version on the same data: /v1/meta answers in full, never 304.
        meta = fresh.get("/v1/meta", headers={"If-None-Match": old_etag})
        assert meta.status_code == 200 and meta.json()["git_commit"] == "a-newer-commit"
        # The old version's ETag on a cached read route: answered in full, never 304 (/v1/meta is
        # never cached, so only a route like this proves the version is part of the ETag).
        stale = fresh.get("/v1/catalogue", headers={"If-None-Match": old_etag})
        assert stale.status_code == 200 and stale.headers["etag"] != old_etag
        # A catalogue route copied in by add_routes shares the one read bucket with /v1/meta
        # (3 reads a minute: meta, the stale read and one more are served, the next is refused).
        junk = fresh.get("/v1/catalogue", headers={"If-None-Match": '"old"'})
        assert [junk.status_code, fresh.get("/v1/catalogue").status_code] == [200, 429]
        assert fresh.get("/healthz").status_code == 200
        body = {"features": [KEY], "cv_folds": 0}
        assert fresh.post("/v1/compute/logit", json=body).status_code == 200
        refused = fresh.post("/v1/compute/logit", json=body)
        assert refused.status_code == 429 and "retry-after" in refused.headers
