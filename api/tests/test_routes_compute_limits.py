"""The compute routes' own rate limits, with the jobs run in-process (no worker is spawned)."""

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fbgc_api.app import create_app
from fbgc_api.compute.data import ComputeData
from fbgc_api.compute.jobs import JOBS
from fbgc_api.routes import compute
from fbgc_api.settings import ApiSettings
from fbgc_api.snapshot.compute_view import compute_data
from fbgc_api.snapshot.model import Snapshot

KEY = "msg_contacts_female_share"


class InProcessPool:
    def __init__(self, data: ComputeData) -> None:
        self.data = data

    async def run(self, name: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        return JOBS[name](self.data, payload)


@pytest.fixture
def client(api_settings: ApiSettings, snapshot: Snapshot) -> Iterator[TestClient]:
    limits = {
        "rate_limits_enabled": True,
        "read_limit": "1/minute",
        "logit_limit": "2/minute",
        "group_test_limit": "2/minute",
        "threshold_limit": "2/minute",
    }
    app = create_app(api_settings.model_copy(update=limits), routers=(compute.build,))
    app.state.snapshot, app.state.pool = snapshot, InProcessPool(compute_data(snapshot))
    started = TestClient(app)  # no `with`: the lifespan (snapshot load, pool) does not run
    yield started
    started.close()


def test_logit_has_its_own_limit_and_headers(client: TestClient) -> None:
    body = {"features": [KEY], "cv_folds": 0}
    answers = [client.post("/v1/compute/logit", json=body) for _ in range(3)]
    assert [a.status_code for a in answers] == [200, 200, 429]
    assert answers[0].headers["x-ratelimit-limit"] == "2"
    refused = answers[2]
    assert refused.json()["error"]["code"] == "rate_limited"
    assert "retry-after" in refused.headers and refused.headers["cache-control"] == "no-store"


def test_group_test_has_its_own_limit_outside_the_read_bucket(client: TestClient) -> None:
    body = {"feature": KEY, "resamples": 200}
    answers = [client.post("/v1/compute/group-test", json=body) for _ in range(3)]
    assert [a.status_code for a in answers] == [200, 200, 429]  # 2/minute here, not 1/minute
    assert answers[0].headers["x-ratelimit-limit"] == "2"
    refused = answers[2]
    assert refused.json()["error"]["code"] == "rate_limited" and "retry-after" in refused.headers


def test_threshold_has_its_own_limit_outside_the_read_bucket(
    client: TestClient, snapshot: Snapshot
) -> None:
    run_id = next(r for r, run in snapshot.runs.items() if "predictions" in run.tables)
    body = {"run_id": run_id, "threshold": 0.5}
    answers = [client.post("/v1/compute/threshold", json=body) for _ in range(3)]
    assert [a.status_code for a in answers] == [200, 200, 429]
    assert answers[0].headers["x-ratelimit-limit"] == "2"
    refused = answers[2]
    assert refused.json()["error"]["code"] == "rate_limited" and "retry-after" in refused.headers
    assert refused.headers["cache-control"] == "no-store"
