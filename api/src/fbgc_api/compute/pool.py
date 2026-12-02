"""A small pool of compute processes with a hard per-job timeout (spec D8).

Each slot owns one spawned process and a pipe. A job waits for a free slot (at most
`workers + queue` jobs are admitted; beyond that `ComputeBusyError`) and runs in the slot's
process from a worker thread, so the event loop keeps serving reads. A job that overruns its
timeout, or whose process dies, gets its process killed; the caller hears at once, and the same
thread then spawns the replacement and waits for it before it frees the slot. So the respawn
time is outside every job's timeout, and a slot is free only when no thread uses its pipe (a
cancelled caller does not free it early). After `stop()` nothing respawns.

One pool serves one event loop: its `free` queue binds to the first loop on which a job has to
wait for a slot. (Successive `asyncio.run` calls work only while no job ever waits.)
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from typing import Any

from fbgc_api.compute.refusal import ComputeRefusalError
from fbgc_api.compute.slot import ComputeBusyError, ComputeFailedError, ComputeTimeoutError, Slot

__all__ = ["ComputeBusyError", "ComputeFailedError", "ComputePool", "ComputeTimeoutError", "Slot"]


def settle(answer: asyncio.Future[Any], outcome: Any) -> None:
    """Give the caller its outcome, unless it stopped waiting (cancelled)."""
    if answer.done():
        return
    if isinstance(outcome, BaseException):
        answer.set_exception(outcome)
    else:
        answer.set_result(outcome)


def post(loop: asyncio.AbstractEventLoop, callback: Callable[..., None], *args: Any) -> None:
    """Run `callback` on the loop from a worker thread; directly if the loop has closed."""
    try:
        loop.call_soon_threadsafe(callback, *args)
    except RuntimeError:  # the loop is closed: nobody waits on it any more
        with contextlib.suppress(RuntimeError):
            callback(*args)


class ComputePool:
    def __init__(self, data: Any, workers: int, queue: int) -> None:
        self.slots = [Slot(data) for _ in range(workers)]
        self.capacity = workers + queue
        self.admitted = 0
        self.stopped = False
        self.free: asyncio.Queue[Slot] = asyncio.Queue()

    def spawn(self) -> None:
        """Blocking: start every process, then wait for each; on any failure stop them all."""
        try:
            for slot in self.slots:
                slot.start()
            for slot in self.slots:
                slot.wait_ready()
        except Exception as error:
            self.stop()
            raise ComputeFailedError("the compute pool did not start") from error

    async def open(self) -> None:
        """The app's entry: spawn in a thread, then fill the free queue on the running loop."""
        await asyncio.to_thread(self.spawn)
        for slot in self.slots:
            self.free.put_nowait(slot)

    def start(self) -> None:
        """Blocking `open()`, called where no loop is running; one loop then uses the pool."""
        self.spawn()
        for slot in self.slots:
            self.free.put_nowait(slot)

    async def run(self, name: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        """The job's result; raises the refusal, busy, timeout or failure as an exception.

        `timeout` covers the job only: waiting for a free slot (and a respawn) is outside it.
        """
        if self.stopped:
            raise ComputeFailedError("the compute pool is stopped")
        if self.admitted >= self.capacity:
            raise ComputeBusyError(name)
        self.admitted += 1
        try:
            slot = await self.free.get()
        except BaseException:
            self.admitted -= 1
            raise
        loop = asyncio.get_running_loop()
        answer: asyncio.Future[tuple[str, Any]] = loop.create_future()
        try:
            loop.run_in_executor(None, self.serve, loop, answer, slot, (name, payload, timeout))
        except BaseException:  # the executor is shut down: the loop is closing
            self.admitted -= 1
            self.free.put_nowait(slot)
            raise
        status, value = await answer
        if status == "refused":
            raise ComputeRefusalError(*value)
        if status == "failed":
            raise ComputeFailedError(value)
        return value

    def serve(self, loop: asyncio.AbstractEventLoop, answer: Any, slot: Slot, job: tuple) -> None:
        """Worker thread: run the job, then free the slot and answer in one loop callback.

        Freeing comes first, so a caller that resumes and asks again is admitted. Only after a
        timeout or a dead process is the caller answered at once and the slot freed after the
        respawn. Whatever is raised, the caller is answered and the slot freed.
        """
        outcome: Any = ComputeFailedError("the compute job was lost")
        try:
            with slot.held():  # refused once the slot is stopped
                try:
                    outcome = slot.call(*job)
                except Exception as error:
                    outcome = error
                if not slot.alive():
                    post(loop, settle, answer, outcome)
                    slot.recover()
        except Exception as error:
            outcome = error
        finally:
            post(loop, self.finish, slot, answer, outcome)

    def finish(self, slot: Slot, answer: asyncio.Future[Any], outcome: Any) -> None:
        """On the loop: free the slot, then answer (a no-op if answered or cancelled)."""
        self.admitted -= 1
        self.free.put_nowait(slot)
        settle(answer, outcome)

    def alive(self) -> bool:
        return bool(self.slots) and all(slot.alive() for slot in self.slots)

    def stop(self) -> None:
        """Stop every slot for good, also with jobs in flight (each slot on its own)."""
        self.stopped = True
        for slot in self.slots:
            with contextlib.suppress(Exception):
                slot.stop()

    async def close(self) -> None:
        """The app's exit: `stop()` in a thread, so the loop is not blocked."""
        await asyncio.to_thread(self.stop)
