"""The compute routes over HTTP: answers, refusals, 404/422/503/504 codes, no caching."""

import logging

import pytest
from fastapi.testclient import TestClient

from fbgc_api.app import create_app
from fbgc_api.compute.pool import ComputeBusyError, ComputeFailedError
from fbgc_api.routes import compute
from fbgc_api.settings import ApiSettings

KEY = "msg_contacts_female_share"


@pytest.fixture(scope="module")
def client(api_settings: ApiSettings):
    with TestClient(create_app(api_settings, routers=(compute.build,))) as started:
        pool = started.app.state.pool  # type: ignore[attr-defined]
        yield started
    assert pool.stopped and not any(slot.alive() for slot in pool.slots)


def replication_run(client: TestClient) -> str:
    return next(r for r in client.app.state.snapshot.runs if r.startswith("2026-replication"))


def test_group_test(client: TestClient) -> None:
    response = client.post("/v1/compute/group-test", json={"feature": KEY, "resamples": 500})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["decision"]["chosen"] == body["result"]["test"]
    assert response.headers["cache-control"] == "no-store"


def test_group_test_refusals(client: TestClient) -> None:
    unknown = client.post("/v1/compute/group-test", json={"feature": "no_such_key"})
    assert unknown.status_code == 422 and unknown.json()["error"]["code"] == "unknown_feature"
    constant = client.post("/v1/compute/group-test", json={"feature": "msg_chars_min"})
    assert constant.status_code == 422 and constant.json()["error"]["code"] == "not_testable"
    extra = client.post("/v1/compute/group-test", json={"feature": KEY, "seed": 1})
    assert extra.json()["error"]["code"] == "invalid_request"


def test_threshold_on_a_holdout_and_a_repeated_run(client: TestClient, nested_run_id: str) -> None:
    holdout = client.post(
        "/v1/compute/threshold", json={"run_id": replication_run(client), "threshold": 0.42}
    ).json()
    assert holdout["evaluation"] == "holdout" and holdout["n_repeats"] == 1
    nested = client.post(
        "/v1/compute/threshold", json={"run_id": nested_run_id, "threshold": 0.5}
    ).json()
    assert nested["evaluation"] == "out_of_fold" and nested["n_repeats"] == 2
    assert nested["metrics"]["accuracy"]["sd"] is not None


def test_threshold_refusals(client: TestClient) -> None:
    missing = client.post("/v1/compute/threshold", json={"run_id": "nope", "threshold": 0.5})
    assert missing.status_code == 404
    group_run = next(r for r in client.app.state.snapshot.runs if "-group_tests-" in r)
    none = client.post("/v1/compute/threshold", json={"run_id": group_run, "threshold": 0.5})
    assert none.status_code == 422 and none.json()["error"]["code"] == "run_has_no_predictions"


def test_logit_with_quick_cv(client: TestClient) -> None:
    body = {"features": [KEY, "msg_chars_mean"], "rows": "train_2019", "cv_folds": 5}
    response = client.post("/v1/compute/logit", json=body)
    assert response.status_code == 200, response.text
    out = response.json()
    assert [c["term"] for c in out["coefficients"]] == ["(Intercept)", KEY, "msg_chars_mean"]
    assert out["cv"]["exploratory"] is True and out["cv"]["folds"] == 5
    unknown = client.post("/v1/compute/logit", json={"features": ["nope"]})
    assert unknown.json()["error"]["code"] == "unknown_feature"


def test_a_timeout_is_504(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(compute.TIMEOUTS, "logit", 0.001)
    response = client.post("/v1/compute/logit", json={"features": [KEY], "cv_folds": 10})
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "compute_timeout"
    monkeypatch.undo()
    assert client.post("/v1/compute/logit", json={"features": [KEY]}).status_code == 200


def test_a_full_queue_is_503(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    async def busy(name: str, payload: dict, timeout: float) -> dict:
        raise ComputeBusyError(name)

    monkeypatch.setattr(client.app.state.pool, "run", busy)
    response = client.post("/v1/compute/logit", json={"features": [KEY]})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "compute_busy"


def test_a_failed_job_is_a_bare_500(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def failed(name: str, payload: dict, timeout: float) -> dict:
        raise ComputeFailedError("LookupError")

    monkeypatch.setattr(client.app.state.pool, "run", failed)
    with caplog.at_level(logging.DEBUG):
        response = client.post("/v1/compute/group-test", json={"feature": KEY})
    assert response.status_code == 500
    assert response.json()["error"] == {
        "code": "internal",
        "message": "internal error",
        "details": None,
    }
    assert KEY not in caplog.text and "Traceback" not in caplog.text


def test_unknown_keys_and_runs_never_reach_the_pool(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def reached(name: str, payload: dict, timeout: float) -> dict:
        raise AssertionError(f"{name} reached the pool")

    monkeypatch.setattr(client.app.state.pool, "run", reached)
    for path, body, status in (
        ("group-test", {"feature": "no_such_key"}, 422),
        ("logit", {"features": [KEY, "no_such_key"]}, 422),
        ("logit", {"features": ["y"]}, 422),
        ("threshold", {"run_id": "nope", "threshold": 0.5}, 404),
    ):
        response = client.post(f"/v1/compute/{path}", json=body)
        assert response.status_code == status, (path, body)


def test_the_pool_fails_safe_on_an_unknown_key_or_run(client: TestClient) -> None:
    """Behind the routes: a KeyError crosses as its class name only; the worker keeps serving."""
    pool = client.app.state.pool  # type: ignore[attr-defined]
    payloads = (
        (
            "group_test",
            {"feature": "no_such_key", "transform": "none", "test": "auto", "resamples": 200},
        ),
        ("threshold", {"run_id": "no-such-run", "threshold": 0.5}),
        ("logit", {"features": ["no_such_key"], "rows": "all", "cv_folds": 0}),
    )
    for name, payload in payloads:
        with pytest.raises(ComputeFailedError) as caught:
            # `portal` is Starlette's TestClient bridge into the app's event loop: the pool is
            # bound to that loop (started by the lifespan), so this is the only way to await it.
            client.portal.call(pool.run, name, payload, 30.0)  # type: ignore[union-attr]
        assert caught.value.args == ("KeyError",)
        assert "no_such_key" not in str(caught.value) and "no-such-run" not in str(caught.value)
    assert pool.alive() and pool.admitted == 0
    assert client.post("/v1/compute/logit", json={"features": [KEY]}).status_code == 200
