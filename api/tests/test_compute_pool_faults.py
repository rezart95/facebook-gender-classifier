"""The compute pool under faults: a cancelled caller, a worker that dies at start, a restart that
fails, and `stop()` with a job in flight. Every test gets its own one-worker pool.
"""

import asyncio
import os
from collections.abc import Callable, Iterator

import pytest

from fbgc_api.compute.pool import ComputeFailedError, ComputePool, ComputeTimeoutError

DATA = {"rows": 3}


class DiesOnLoad:
    """Worker data whose unpickling ends the process at once: a worker that dies at start."""

    def __reduce__(self):
        return os._exit, (3,)


@pytest.fixture
def make_pool() -> Iterator[Callable[[int], ComputePool]]:
    pools: list[ComputePool] = []

    def make(queue: int = 0) -> ComputePool:
        pool = ComputePool(DATA, workers=1, queue=queue)
        pools.append(pool)
        pool.start()
        return pool

    yield make
    for pool in pools:
        pool.stop()


def run(pool: ComputePool, name: str, payload: dict, timeout: float = 30.0) -> dict:
    return asyncio.run(pool.run(name, payload, timeout))


def test_a_cancelled_job_keeps_its_slot_until_its_worker_answers(make_pool) -> None:
    pool = make_pool(queue=1)

    async def cancel_then_ask() -> tuple[asyncio.Task, dict]:
        first = asyncio.create_task(pool.run("pause", {"seconds": 1}, 30.0))
        await asyncio.sleep(0.3)
        first.cancel()
        return first, await pool.run("pause", {"seconds": 0}, 5.0)

    first, second = asyncio.run(cancel_then_ask())
    assert first.cancelled()
    assert second == {"slept": 0}
    assert pool.admitted == 0


def test_a_worker_that_dies_at_start_fails_the_job_and_the_slot_recovers(make_pool) -> None:
    pool = make_pool()
    slot = pool.slots[0]
    slot.data = DiesOnLoad()
    with pytest.raises(ComputeTimeoutError):
        run(pool, "pause", {"seconds": 30}, timeout=0.3)
    assert slot.process is None  # the replacement died at start; the slot waits for a job
    with pytest.raises(ComputeFailedError):
        run(pool, "pause", {"seconds": 0})
    assert slot.process is None
    slot.data = DATA
    assert run(pool, "pause", {"seconds": 0}) == {"slept": 0}
    assert pool.alive()


def test_restarts_that_fail_leave_the_slot_restartable(
    make_pool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first failure is in the recovery after a timeout, the second in the next job's own
    restart (a `ComputeFailedError`); the third job starts a worker and runs."""
    pool = make_pool()
    slot = pool.slots[0]
    failures = [OSError("no process this time"), OSError("nor this time")]
    real_start = slot.start

    def flaky_start() -> None:
        if failures:
            raise failures.pop()
        real_start()

    monkeypatch.setattr(slot, "start", flaky_start)
    with pytest.raises(ComputeTimeoutError):
        run(pool, "pause", {"seconds": 30}, timeout=0.3)
    assert len(failures) == 1 and slot.process is None
    with pytest.raises(ComputeFailedError):
        run(pool, "pause", {"seconds": 0})
    assert not failures
    assert run(pool, "pause", {"seconds": 0}) == {"slept": 0}


def test_stop_with_a_job_in_flight_leaves_no_live_worker(make_pool) -> None:
    pool = make_pool()
    slot = pool.slots[0]
    old = slot.process

    async def stop_while_busy() -> list:
        job = asyncio.create_task(pool.run("pause", {"seconds": 5}, 30.0))
        await asyncio.sleep(0.3)  # the job is in its worker (it fails the same way if not yet)
        await asyncio.to_thread(pool.stop)
        return await asyncio.gather(job, return_exceptions=True)

    [outcome] = asyncio.run(stop_while_busy())
    assert isinstance(outcome, ComputeFailedError)
    assert old is not None and not old.is_alive()
    assert slot.process is None and not pool.alive()
    with pytest.raises(ComputeFailedError):
        run(pool, "pause", {"seconds": 0})
    assert slot.process is None
