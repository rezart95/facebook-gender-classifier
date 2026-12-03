"""The loop a compute worker process runs: receive (job, payload), answer (status, value).

The worker gets the snapshot's arrays once, as its start argument, and imports the jobs (scipy,
the glm stack) before it sends READY with the job names: the pool waits for READY outside every
job's timeout, so a new or respawned worker's cold import never counts against its first job
(the 2 s threshold timeout could otherwise kill cold workers in a loop). Answers:
- ("ok", result dict);
- ("refused", (code, message, details)) for a `ComputeRefusalError`;
- ("failed", exception class name) for anything else (no message: it could hold data).
`None` or a closed pipe ends the loop.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from multiprocessing.connection import Connection
from typing import Any

from fbgc_api.compute.refusal import ComputeRefusalError

READY = "ready"
Job = Callable[[Any, dict[str, Any]], dict[str, Any]]
Answer = tuple[str, Any]


def child_end(connection: Connection) -> Any:
    """The worker's pipe end as a spawn argument.

    On Windows a pickled connection leaves a duplicate of its handle in this process for the
    child to take over when it unpickles its arguments: a child that dies before then leaves the
    pipe open (and the duplicate leaked). Here the handle is duplicated straight into the child as
    it is created, so the pipe breaks whenever the child dies. Elsewhere spawn passes the file
    descriptor at exec already.
    """
    if sys.platform == "win32":
        return WindowsChildEnd(connection.fileno())
    return connection


if sys.platform == "win32":
    from multiprocessing.connection import PipeConnection
    from multiprocessing.context import get_spawning_popen

    class WindowsChildEnd:
        def __init__(self, handle: int) -> None:
            self.handle = handle

        def __reduce__(self) -> tuple[type[PipeConnection], tuple[int]]:
            popen = get_spawning_popen()  # set while Process.start() pickles the arguments
            if popen is None:
                raise RuntimeError("a child pipe end is pickled only by Process.start()")
            return PipeConnection, (popen.duplicate_for_child(self.handle),)


def answer(jobs: Mapping[str, Job], name: str, data: Any, payload: dict[str, Any]) -> Answer:
    try:
        return "ok", jobs[name](data, payload)
    except ComputeRefusalError as refusal:
        return "refused", (refusal.code, refusal.message, refusal.details)
    except Exception as error:  # reported by class name only
        return "failed", type(error).__name__


def worker_main(connection: Connection, data: Any) -> None:
    from fbgc_api.compute.jobs import JOBS  # heavy: before READY, so outside any job's timeout

    connection.send((READY, sorted(JOBS)))
    while True:
        try:
            message = connection.recv()
        except (EOFError, OSError):
            return
        if message is None:
            return
        name, payload = message
        connection.send(answer(JOBS, name, data, payload))
