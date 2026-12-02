"""One compute slot: a spawned worker process and its pipe, used by one job at a time.

Every failure in `call` is a `ComputeFailedError`/`ComputeTimeoutError` that discards the process
(`recover()` or the next `call` respawns; after `stop()`, `start()` refuses). While a thread
holds the slot, `stop()` only kills and that thread closes the pipe."""

from __future__ import annotations

import contextlib
import multiprocessing
import threading
from collections.abc import Iterator
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from typing import Any, cast

from fbgc_api.compute.worker import READY, worker_main

START_TIMEOUT = 120.0


class ComputeBusyError(RuntimeError):
    """Every slot is taken and the queue is full."""


class ComputeTimeoutError(RuntimeError):
    """The job overran its timeout; its process was killed (and is replaced)."""


class ComputeFailedError(RuntimeError):
    """The job raised an unexpected exception, its process died, or the pool is stopped."""


def kill(process: BaseProcess) -> None:
    with contextlib.suppress(Exception):
        process.kill()
        process.join(5)


class Slot:
    def __init__(self, data: Any) -> None:
        self.data = data
        self.context = multiprocessing.get_context("spawn")
        self.process: BaseProcess | None = None
        self.connection: Connection | None = None
        self.ready = self.busy = self.stopped = False
        self.lock = threading.Lock()

    def start(self) -> None:
        """Spawn the process (not waiting for it); refused once the slot is stopped."""
        with self.lock:
            if self.stopped:
                raise ComputeFailedError("the compute pool is stopped")
            parent, child = self.context.Pipe()
            process = self.context.Process(target=worker_main, args=(child, self.data), daemon=True)
            try:
                process.start()
            except BaseException:
                parent.close()
                raise
            finally:
                child.close()
            self.process, self.ready = process, False
            self.connection = cast(Connection, parent)  # PipeConnection on Windows

    def wait_ready(self) -> None:
        """Block until the process has loaded its data, or raise `ComputeFailedError`."""
        connection = self.connection
        if self.ready:
            return
        try:
            ok = connection is not None and connection.poll(START_TIMEOUT)
            ok = ok and cast(Connection, connection).recv()[0] == READY
        except (EOFError, OSError):
            ok = False
        if not ok:
            raise ComputeFailedError("a compute worker did not start")
        self.ready = True

    def restart(self) -> None:
        """Replace the process and wait for it; on failure the slot is left empty."""
        self.discard()
        try:
            self.start()
            self.wait_ready()
        except BaseException:
            self.discard()
            raise

    def recover(self) -> None:
        """After a job: replace a dead or discarded process; a failure waits for the next job."""
        if not self.alive():
            with contextlib.suppress(Exception):
                self.restart()

    def call(self, name: str, payload: dict[str, Any], timeout: float) -> tuple[str, Any]:
        """Blocking: run one job in this slot's process (called from a thread holding it)."""
        try:
            if not self.alive():
                self.restart()
            self.wait_ready()
            connection = cast(Connection, self.connection)
            connection.send((name, payload))
            if connection.poll(timeout):
                return connection.recv()
        except Exception:
            self.discard()
            raise ComputeFailedError("a compute worker stopped") from None
        self.discard()
        raise ComputeTimeoutError(name)

    @contextlib.contextmanager
    def held(self) -> Iterator[None]:
        """Mark the slot in use by this thread; refused once stopped."""
        with self.lock:
            if self.stopped:
                raise ComputeFailedError("the compute pool is stopped")
            self.busy = True
        try:
            yield
        finally:
            with self.lock:
                self.busy, stopped = False, self.stopped
            if stopped:
                self.discard()

    def discard(self) -> None:
        """Kill the process and close the pipe; safe to repeat, never raises."""
        with self.lock:
            process, connection = self.process, self.connection
            self.process, self.connection, self.ready = None, None, False
        if process is not None:
            kill(process)
        if connection is not None:
            with contextlib.suppress(OSError):
                connection.close()

    def alive(self) -> bool:
        process = self.process
        return process is not None and process.is_alive()

    def stop(self) -> None:
        """Stop for good. With a job in flight, kill only; the job's thread closes the pipe."""
        with self.lock:
            self.stopped = True
            busy, process = self.busy, self.process
        if not busy:
            self.discard()
        elif process is not None:
            kill(process)
