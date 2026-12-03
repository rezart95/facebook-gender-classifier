"""The compute pool when a worker dies before it is ready: noticed at once, never after the
start timeout (on Windows the pipe alone would not show it), and no handle stays behind.
"""

import asyncio
import os
import time

import pytest

from fbgc_api.compute import slot as slot_module
from fbgc_api.compute.pool import ComputeFailedError, ComputePool, ComputeTimeoutError, Slot

DATA = {"rows": 3}
START_TIMEOUT = 30.0  # patched in; every test must finish far below it
FAST = 8.0


class DiesOnLoad:
    """Unpickled in the worker, this ends the process at once."""

    def __reduce__(self):
        return os._exit, (3,)


@pytest.fixture(autouse=True)
def short_start_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(slot_module, "START_TIMEOUT", START_TIMEOUT)


def test_close_right_after_a_timeout_returns_at_once() -> None:
    pool = ComputePool(DATA, workers=1, queue=0)

    async def time_out_then_close() -> None:
        await pool.open()
        with pytest.raises(ComputeTimeoutError):
            await pool.run("pause", {"seconds": 30}, 0.3)
        await pool.close()  # the replacement is still starting

    began = time.monotonic()
    asyncio.run(time_out_then_close())
    assert time.monotonic() - began < FAST
    assert pool.admitted == 0
    assert pool.slots[0].process is None and not pool.alive()


def test_a_worker_that_dies_during_bootstrap_fails_open_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(slot_module, "worker_main", DiesOnLoad())  # dies before its arguments
    pool = ComputePool(DATA, workers=1, queue=0)
    began = time.monotonic()
    with pytest.raises(ComputeFailedError):
        asyncio.run(pool.open())
    assert time.monotonic() - began < FAST
    assert pool.slots[0].process is None


def test_the_pipe_breaks_when_its_worker_dies_during_bootstrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No copy of the child's pipe end stays in this process (no leaked handle)."""
    monkeypatch.setattr(slot_module, "worker_main", DiesOnLoad())
    slot = Slot(DATA)
    slot.start()
    process, connection = slot.process, slot.connection
    assert process is not None and connection is not None
    process.join(FAST)
    try:
        with pytest.raises((EOFError, OSError)):
            connection.poll(0) and connection.recv()
    finally:
        slot.discard()
