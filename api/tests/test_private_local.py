"""Before the launch gate a private snapshot is served to loopback clients only (parent rule 10).

The private database is an invented copy of the synthetic test fixture: every pid becomes a
P-ID and every run becomes private. No real data is involved.
"""

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from fbgc_api.app import create_app
from fbgc_api.routes import meta
from fbgc_api.settings import ApiSettings
from fbgc_api.snapshot.errors import SnapshotError
from fbgc_api.snapshot.load import load_snapshot

LOOPBACK = ("127.0.0.1", 50000)
PATHS = ("/v1/participants", "/v1/meta", "/healthz", "/v1/nowhere", "/v1/openapi.json", "/docs")
PROXY_HEADERS = (
    "cf-connecting-ip",
    "x-forwarded-for",
    "forwarded",
    "x-real-ip",
    "x-forwarded-host",
    "via",
    "true-client-ip",
)
TO_PRIVATE = (
    "UPDATE participants SET pid = 'P' || substr(pid, 2)",
    "UPDATE feature_values SET pid = 'P' || substr(pid, 2)",
    "UPDATE predictions SET pid = 'P' || substr(pid, 2)",
    "UPDATE model_runs SET source = 'private'",
)


@pytest.fixture(scope="module")
def private_url(seeded_url: str, tmp_path_factory: pytest.TempPathFactory) -> str:
    copy = tmp_path_factory.mktemp("private") / "private.sqlite"
    source = sa.create_engine(seeded_url).raw_connection()
    target = sa.create_engine(f"sqlite:///{copy.as_posix()}").raw_connection()
    source.driver_connection.backup(target.driver_connection)
    source.close()
    with target.driver_connection as connection:
        connection.execute("PRAGMA foreign_keys = OFF")
        for statement in TO_PRIVATE:
            connection.execute(statement)
    target.close()
    return f"sqlite:///{copy.as_posix()}"


def private(url: str, **overrides: object) -> ApiSettings:
    values = {"database_url": url, "data_source": "private", "require_readonly": False}
    return ApiSettings.model_validate({**values, "compute_workers": 1, **overrides})


@pytest.fixture(scope="module")
def started(private_url: str):
    app = create_app(private(private_url, rate_limits_enabled=False))
    with TestClient(app, client=LOOPBACK) as client:
        yield client


def remote(client: TestClient, host: str) -> TestClient:
    """A second client on the same started app, connecting from `host`."""
    return TestClient(client.app, client=(host, 50000))


def test_a_private_copy_loads_and_serves_a_loopback_client(started: TestClient) -> None:
    response = started.get("/v1/meta")
    assert response.status_code == 200
    assert response.json()["source"] == "private"
    assert started.get("/v1/participants").status_code == 200
    assert remote(started, "::1").get("/v1/meta").status_code == 200
    assert remote(started, "127.8.9.10").get("/v1/meta").status_code == 200


@pytest.mark.parametrize("header", PROXY_HEADERS)
def test_a_proxied_request_is_refused(started: TestClient, header: str) -> None:
    response = started.get("/v1/participants", headers={header: "127.0.0.1"})
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "local_only"
    assert response.headers["cache-control"] == "no-store"
    assert "P" + "001" not in response.text


@pytest.mark.parametrize("host", ["203.0.113.5", "192.168.1.20", "10.0.0.1", "testclient"])
def test_a_non_loopback_client_is_refused(started: TestClient, host: str) -> None:
    for path in PATHS:
        response = remote(started, host).get(path)
        assert response.status_code == 403, path
        assert response.json() == {
            "error": {
                "code": "local_only",
                "message": "private data is served to local clients only before launch",
                "details": None,
            }
        }
        assert response.headers["cache-control"] == "no-store"
    assert remote(started, host).post("/v1/compute/threshold", json={}).status_code == 403


def test_private_behind_cloudflare_is_refused_at_startup(private_url: str) -> None:
    with pytest.raises(SnapshotError, match="TRUST_CLOUDFLARE"):
        load_snapshot(private(private_url, trust_cloudflare=True))


@pytest.mark.parametrize(
    "origins",
    [
        "https://example.org",
        "http://localhost:4321,https://site.example",
        "*",
        "http://localhost.example.org",
        "http://localhost@evil.example",
        "http://[::1",
    ],
)
def test_private_with_a_non_local_origin_is_refused_at_startup(
    private_url: str, origins: str
) -> None:
    with pytest.raises(SnapshotError, match="allowed origins are not local"):
        load_snapshot(private(private_url, allowed_origins=origins))


def test_private_with_local_origins_loads(private_url: str) -> None:
    origins = "http://localhost:4321,http://127.0.0.1:8000,https://localhost,http://[::1]:3000"
    assert load_snapshot(private(private_url, allowed_origins=origins)).source == "private"


def test_private_with_pgservice_set_is_refused_at_load(
    private_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PGSERVICE", "somewhere")
    with pytest.raises(SnapshotError, match="local database"):
        load_snapshot(private(private_url))


def test_synthetic_snapshots_serve_any_client(api_settings: ApiSettings) -> None:
    synthetic = api_settings.model_copy(update={"trust_cloudflare": True})
    with TestClient(create_app(synthetic, routers=(meta.build,)), client=("203.0.113.5", 1)) as c:
        assert c.get("/v1/meta").status_code == 200
        assert c.get("/v1/meta", headers={"x-forwarded-for": "203.0.113.5"}).status_code == 200


def test_the_private_fixture_holds_no_s_ids(private_url: str) -> None:
    engine = sa.create_engine(private_url)
    with engine.connect() as connection:
        found = connection.execute(sa.text("SELECT count(*) FROM participants WHERE pid LIKE 'S%'"))
        assert found.scalar() == 0
    engine.dispose()
