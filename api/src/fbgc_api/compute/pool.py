"""A small pool of compute processes with a hard per-job timeout (spec D8).

Each slot owns one spawned process and a pipe. A job waits for a free slot (at most
`workers + queue` jobs are admitted; beyond that `ComputeBusyError`), runs in the slot's process,
and is awaited from a thread so the event loop keeps serving reads. A job that overruns its
timeout gets its process killed and replaced; a process that dies is replaced too.
"""

from __future__ import annotations

import asyncio
import multiprocessing
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from typing import Any, cast

from fbgc_api.compute.refusal import ComputeRefusalError
from fbgc_api.compute.worker import READY, worker_main

START_TIMEOUT = 120.0


class ComputeBusyError(RuntimeError):
    """Every slot is taken and the queue is full."""


class ComputeTimeoutError(RuntimeError):
    """The job overran its timeout; its process was replaced."""


class ComputeFailedError(RuntimeError):
    """The job raised an unexpected exception, or its process died."""


class Slot:
    def __init__(self, data: Any) -> None:
        self.data = data
        self.context = multiprocessing.get_context("spawn")
        self.process: BaseProcess | None = None
        self.connection: Connection | None = None
        self.ready = False

    def start(self) -> None:
        parent, child = self.context.Pipe()
        process = self.context.Process(target=worker_main, args=(child, self.data), daemon=True)
        process.start()
        child.close()
        self.process, self.ready = process, False
        self.connection = cast(Connection, parent)  # PipeConnection on Windows

    def wait_ready(self) -> None:
        assert self.connection is not None
        if self.ready:
            return
        if not self.connection.poll(START_TIMEOUT) or self.connection.recv()[0] != READY:
            raise ComputeFailedError("a compute worker did not start")
        self.ready = True

    def restart(self) -> None:
        self.stop()
        self.start()

    def call(self, name: str, payload: dict[str, Any], timeout: float) -> tuple[str, Any]:
        """Blocking: run one job in this slot's process (called from a thread)."""
        self.wait_ready()
        assert self.connection is not None
        try:
            self.connection.send((name, payload))
            if not self.connection.poll(timeout):
                self.restart()
                raise ComputeTimeoutError(name)
            return self.connection.recv()
        except (EOFError, OSError, BrokenPipeError):
            self.restart()
            raise ComputeFailedError("a compute worker stopped") from None

    def alive(self) -> bool:
        return self.process is not None and self.process.is_alive()

    def stop(self) -> None:
        if self.process is not None and self.process.is_alive():
            self.process.kill()
            self.process.join(5)
        if self.connection is not None:
            self.connection.close()
        self.process = self.connection = None


class ComputePool:
    def __init__(self, data: Any, workers: int, queue: int) -> None:
        self.slots = [Slot(data) for _ in range(workers)]
        self.capacity = workers + queue
        self.admitted = 0
        self.free: asyncio.Queue[Slot] = asyncio.Queue()

    def start(self) -> None:
        """Start every process, then wait until each one has loaded its data."""
        for slot in self.slots:
            slot.start()
        for slot in self.slots:
            slot.wait_ready()
            self.free.put_nowait(slot)

    async def run(self, name: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        """The job's result; raises the refusal, busy, timeout or failure as an exception."""
        if self.admitted >= self.capacity:
            raise ComputeBusyError(name)
        self.admitted += 1
        try:
            slot = await self.free.get()
            try:
                status, value = await asyncio.to_thread(slot.call, name, payload, timeout)
            finally:
                self.free.put_nowait(slot)
        finally:
            self.admitted -= 1
        if status == "refused":
            raise ComputeRefusalError(*value)
        if status == "failed":
            raise ComputeFailedError(value)
        return value

    def alive(self) -> bool:
        return bool(self.slots) and all(slot.alive() for slot in self.slots)

    def stop(self) -> None:
        for slot in self.slots:
            slot.stop()
