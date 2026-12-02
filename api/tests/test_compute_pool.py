"""The compute pool: answers, refusals, a timed-out worker replaced, a full queue refused.

Every test gets its own pool (one spawned worker unless it says otherwise).
"""

import asyncio
import os
from collections.abc import Iterator

import pytest

from fbgc_api.compute.pool import (
    ComputeBusyError,
    ComputeFailedError,
    ComputePool,
    ComputeTimeoutError,
)
from fbgc_api.compute.refusal import ComputeRefusalError

DATA = {"rows": 3}


class DiesOnLoad:
    """Worker data whose unpickling ends the process at once: a worker that dies at start."""

    def __reduce__(self):
        return os._exit, (3,)


@pytest.fixture
def pool() -> Iterator[ComputePool]:
    started = ComputePool(DATA, workers=1, queue=0)
    started.start()
    first = [slot.process for slot in started.slots]
    yield started
    started.stop()
    assert all(slot.process is None for slot in started.slots)
    assert not any(process is not None and process.is_alive() for process in first)


def run(pool: ComputePool, name: str, payload: dict, timeout: float = 30.0) -> dict:
    return asyncio.run(pool.run(name, payload, timeout))


def test_a_job_runs_in_a_worker(pool: ComputePool) -> None:
    assert run(pool, "pause", {"seconds": 0}) == {"slept": 0}
    assert pool.alive()


def test_an_unexpected_error_crosses_as_its_class_name_only(pool: ComputePool) -> None:
    with pytest.raises(ComputeFailedError) as caught:
        run(pool, "fail", {})
    assert str(caught.value) == "LookupError"


def test_a_refusal_crosses_with_its_code_message_and_details(pool: ComputePool) -> None:
    with pytest.raises(ComputeRefusalError) as caught:
        run(pool, "refuse", {"why": "a test"})
    refusal = caught.value
    assert (refusal.code, refusal.message) == ("refused", "refused on purpose")
    assert refusal.details == {"why": "a test"}
    assert run(pool, "pause", {"seconds": 0}) == {"slept": 0}


def test_a_timed_out_worker_is_killed_and_replaced(pool: ComputePool) -> None:
    old = pool.slots[0].process
    with pytest.raises(ComputeTimeoutError):
        run(pool, "pause", {"seconds": 30}, timeout=0.5)
    assert old is not None and not old.is_alive()
    assert pool.slots[0].process is not old and pool.alive()
    assert run(pool, "pause", {"seconds": 0}) == {"slept": 0}


def test_a_full_queue_is_refused(pool: ComputePool) -> None:
    async def two_at_once() -> list:
        return await asyncio.gather(
            pool.run("pause", {"seconds": 1}, 30.0),
            pool.run("pause", {"seconds": 0}, 30.0),
            return_exceptions=True,
        )

    first, second = asyncio.run(two_at_once())
    assert first == {"slept": 1}
    assert isinstance(second, ComputeBusyError)
    assert pool.admitted == 0


def test_back_to_back_jobs_are_never_refused_below_capacity(pool: ComputePool) -> None:
    """The slot is counted free before the caller resumes, so its next job is admitted."""

    async def back_to_back() -> list:
        return [await pool.run("pause", {"seconds": 0}, 30.0) for _ in range(50)]

    assert asyncio.run(back_to_back()) == [{"slept": 0}] * 50
    assert pool.admitted == 0


def test_open_and_close_serve_from_the_running_loop() -> None:
    pool = ComputePool(DATA, workers=2, queue=0)

    async def lifecycle() -> tuple[list, list]:
        await pool.open()
        try:
            jobs = (pool.run("pause", {"seconds": 0}, 30.0) for _ in pool.slots)
            answers = await asyncio.gather(*jobs)
            processes = [slot.process for slot in pool.slots]
        finally:
            await pool.close()
        return answers, processes

    answers, processes = asyncio.run(lifecycle())
    assert answers == [{"slept": 0}, {"slept": 0}]
    assert all(process is not None and not process.is_alive() for process in processes)
    assert not pool.alive()


def test_a_failed_start_stops_the_workers_already_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = ComputePool(DATA, workers=2, queue=0)
    first, second = pool.slots
    second.data = DiesOnLoad()
    started = []
    real_start = first.start

    def recording_start() -> None:
        real_start()
        started.append(first.process)

    monkeypatch.setattr(first, "start", recording_start)
    with pytest.raises(ComputeFailedError):
        asyncio.run(pool.open())
    assert len(started) == 1 and not started[0].is_alive()
    assert first.process is None and second.process is None
