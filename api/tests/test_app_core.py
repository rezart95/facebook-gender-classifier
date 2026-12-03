"""The app: lifespan loads the snapshot and starts the pool; meta and health; 503 before load."""

import logging
from dataclasses import replace

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from fbgc_api.app import create_app
from fbgc_api.errors import ApiError
from fbgc_api.routes.deps import find_run, records, run_table
from fbgc_api.settings import ApiSettings
from fbgc_api.snapshot.compute_view import compute_data
from fbgc_api.snapshot.errors import SnapshotError
from fbgc_api.snapshot.model import Snapshot


@pytest.fixture(scope="module")
def client(api_settings: ApiSettings):
    with TestClient(create_app(api_settings)) as started:
        pool = started.app.state.pool  # type: ignore[attr-defined]
        yield started
    assert started.app.state.pool is None  # type: ignore[attr-defined]
    assert pool.stopped and not any(slot.alive() for slot in pool.slots)


def test_meta_says_what_is_served(client: TestClient) -> None:
    body = client.get("/v1/meta").json()
    assert body["source"] == "synthetic"
    assert len(body["fingerprint"]) == 64
    assert body["counts"]["participants"] == 367
    assert (body["api_version"], body["git_commit"]) == ("0.1.0", "unknown")


def test_health_and_readiness(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").json() == {"status": "ready", "snapshot": True, "pool": True}
    assert client.get("/readyz").headers["cache-control"] == "no-store"


def test_before_the_snapshot_is_loaded_reads_answer_503(api_settings: ApiSettings) -> None:
    cold = TestClient(create_app(api_settings))  # no `with`: the lifespan does not run
    response = cold.get("/v1/meta")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "snapshot_not_ready"
    assert cold.get("/readyz").json()["error"]["details"] == {"snapshot": False, "pool": False}
    assert cold.get("/healthz").status_code == 200


def test_the_app_refuses_to_start_on_the_wrong_source(api_settings: ApiSettings) -> None:
    wrong = api_settings.model_copy(update={"data_source": "private"})
    with pytest.raises(SnapshotError), TestClient(create_app(wrong)):
        pass


def test_an_unreachable_database_is_refused_without_its_address(
    api_settings: ApiSettings, caplog: pytest.LogCaptureFixture
) -> None:
    url = "postgresql+psycopg://reader:hunter2-not-real@127.0.0.1:54329/fbgc?connect_timeout=3"
    unreachable = api_settings.model_copy(update={"database_url": SecretStr(url)})
    app = create_app(unreachable)
    with caplog.at_level(logging.DEBUG), pytest.raises(SnapshotError) as refused, TestClient(app):
        pass
    assert "OperationalError" in str(refused.value)
    assert refused.value.__cause__ is None and refused.value.__suppress_context__
    logged = [(r.getMessage(), r.exc_info, r.exc_text) for r in caplog.records]
    assert any("OperationalError" in message for message, _, _ in logged)
    for message, exc_info, exc_text in logged:
        assert exc_info is None and exc_text is None
        for secret in ("127.0.0.1", "54329", "hunter2", "postgresql", "Traceback"):
            assert secret not in message


def test_compute_data_carries_every_run_with_predictions(
    snapshot: Snapshot, nested_run_id: str
) -> None:
    data = compute_data(snapshot)
    assert list(data.frame.columns[-1:]) == ["y"]
    assert len(data.frame) == 367
    assert data.evaluations[nested_run_id] == "out_of_fold"
    assert set(data.split.dropna().unique()) == {"train", "test"}


def test_compute_data_holds_the_catalogue_keys_and_y_only(snapshot: Snapshot) -> None:
    data = compute_data(snapshot)
    assert list(data.frame.columns) == [*snapshot.data.catalogue.keys(), "y"]
    extra = snapshot.data.features.assign(name="someone")
    with pytest.raises(SnapshotError, match="catalogue"):
        compute_data(replace(snapshot, data=replace(snapshot.data, features=extra)))


def test_find_run_and_run_table_answer_404(snapshot: Snapshot, nested_run_id: str) -> None:
    assert find_run(snapshot, nested_run_id) is snapshot.runs[nested_run_id]
    assert len(run_table(snapshot, nested_run_id, "predictions")) > 0
    with pytest.raises(ApiError) as missing_run:
        find_run(snapshot, "no-such-run")
    assert (missing_run.value.status, missing_run.value.code) == (404, "not_found")
    with pytest.raises(ApiError) as missing_table:
        run_table(snapshot, nested_run_id, "stepwise")
    assert (missing_table.value.status, missing_table.value.code) == (404, "table_absent")


def test_records_turn_missing_values_into_none() -> None:
    frame = pd.DataFrame(
        {"a": [1.5, float("nan")], "b": pd.array([1, None], dtype="Int64"), "c": ["x", None]}
    )
    assert records(frame) == [{"a": 1.5, "b": 1, "c": "x"}, {"a": None, "b": None, "c": None}]
