"""The compute pool: answers, refusals, a timed-out worker replaced, a full queue refused."""

import asyncio

import pytest

from fbgc_api.compute.pool import (
    ComputeBusyError,
    ComputeFailedError,
    ComputePool,
    ComputeTimeoutError,
)


@pytest.fixture(scope="module")
def pool():
    started = ComputePool({"rows": 3}, workers=1, queue=0)
    started.start()
    yield started
    started.stop()


def run(pool: ComputePool, name: str, payload: dict, timeout: float = 30.0) -> dict:
    return asyncio.run(pool.run(name, payload, timeout))


def test_a_job_runs_in_a_worker(pool: ComputePool) -> None:
    assert run(pool, "pause", {"seconds": 0}) == {"slept": 0}
    assert pool.alive()


def test_an_unexpected_error_crosses_as_its_class_name_only(pool: ComputePool) -> None:
    with pytest.raises(ComputeFailedError) as caught:
        run(pool, "fail", {})
    assert str(caught.value) == "LookupError"


def test_a_timed_out_worker_is_replaced(pool: ComputePool) -> None:
    old = pool.slots[0].process
    with pytest.raises(ComputeTimeoutError):
        run(pool, "pause", {"seconds": 30}, timeout=0.5)
    assert pool.slots[0].process is not old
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
