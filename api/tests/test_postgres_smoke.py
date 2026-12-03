"""A smoke pass over every route on PostgreSQL, connected as the SELECT-only role.

Runs in the CI database job after the load and the two publishes; skipped elsewhere.
"""

import os

import pytest
from fastapi.testclient import TestClient

from fbgc_api.app import create_app
from fbgc_api.settings import ApiSettings

READER = os.environ.get("FBGC_API_TEST_DATABASE_URL")
KEY = "msg_contacts_female_share"
pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(READER is None, reason="needs the CI database job's reader URL"),
]


@pytest.fixture(scope="module")
def client():
    settings = ApiSettings(
        database_url=READER, require_readonly=True, compute_workers=1, rate_limits_enabled=False
    )
    with TestClient(create_app(settings)) as started:
        yield started


def test_every_read_route(client: TestClient) -> None:
    runs = client.get("/v1/runs").json()["items"]
    assert runs
    paths = ["/v1/meta", "/v1/catalogue", "/v1/participants", "/v1/traces", "/v1/participants/S001"]
    paths += [f"/v1/features/{KEY}/distribution", f"/v1/features/matrix?keys={KEY}"]
    for run in runs:
        paths += [f"/v1/runs/{run['run_id']}"]
        table_routes = {"group_tests": "group-tests"}
        paths += [
            f"/v1/runs/{run['run_id']}/{table_routes.get(t, t)}"
            for t in run["has"]
            if t != "predictions"
        ]
    for path in paths:
        response = client.get(path)
        assert response.status_code == 200, (path, response.text[:200])


def test_every_compute_route(client: TestClient) -> None:
    with_predictions = [
        r for r in client.get("/v1/runs").json()["items"] if "predictions" in r["has"]
    ]
    assert with_predictions
    for run in with_predictions:
        body = {"run_id": run["run_id"], "threshold": 0.5}
        assert client.post("/v1/compute/threshold", json=body).status_code == 200
    group = client.post("/v1/compute/group-test", json={"feature": KEY, "resamples": 200})
    assert group.status_code == 200
    logit = client.post("/v1/compute/logit", json={"features": [KEY], "rows": "train_2019"})
    assert logit.status_code == 200
