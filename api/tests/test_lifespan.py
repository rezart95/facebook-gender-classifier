"""Startup refusals name what failed (no URL, no data), and a failed pool start still closes it."""

import logging

import pytest
from fastapi.testclient import TestClient

from fbgc_api import lifespan
from fbgc_api.app import create_app
from fbgc_api.compute.pool import ComputeFailedError, ComputePool
from fbgc_api.routes import meta
from fbgc_api.settings import ApiSettings
from fbgc_api.snapshot.errors import SnapshotError

PID = "P" + "012"


def refusal(settings: ApiSettings, caplog: pytest.LogCaptureFixture) -> tuple[str, list[str]]:
    app = create_app(settings, routers=(meta.build,))
    with caplog.at_level(logging.DEBUG), pytest.raises(SnapshotError) as refused, TestClient(app):
        pass
    error = refused.value  # nothing of the original failure is attached
    assert error.__cause__ is None and (error.__context__ is None or error.__suppress_context__)
    logged = [record.getMessage() for record in caplog.records]
    for record in caplog.records:
        assert record.exc_info is None and record.exc_text is None
    return str(refused.value), logged


def test_a_missing_database_url_is_named(
    api_settings: ApiSettings, caplog: pytest.LogCaptureFixture
) -> None:
    message, logged = refusal(api_settings.model_copy(update={"database_url": None}), caplog)
    assert message == "DATABASE_URL is not set"
    assert "refusing to start: DATABASE_URL is not set" in logged
    assert not any("could not be read" in line for line in logged)


def test_a_compute_view_failure_is_not_called_a_database_failure(
    api_settings: ApiSettings, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(snapshot: object) -> None:
        raise KeyError(PID)

    monkeypatch.setattr(lifespan, "compute_data", broken)
    message, logged = refusal(api_settings, caplog)
    assert message == "the compute view could not be built (KeyError)"
    assert f"refusing to start: {message}" in logged
    assert not any("database" in line or PID in line for line in logged)


def test_a_failed_pool_start_still_closes_the_pool(
    api_settings: ApiSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed: list[ComputePool] = []
    real_close = ComputePool.close

    async def failing_open(self: ComputePool) -> None:
        raise ComputeFailedError("the compute pool did not start")

    async def recording_close(self: ComputePool) -> None:
        closed.append(self)
        await real_close(self)

    monkeypatch.setattr(ComputePool, "open", failing_open)
    monkeypatch.setattr(ComputePool, "close", recording_close)
    app = create_app(api_settings, routers=(meta.build,))
    with pytest.raises(ComputeFailedError), TestClient(app):
        pass
    assert len(closed) == 1 and closed[0].stopped
    assert app.state.snapshot is None and app.state.pool is None
