"""The loop a compute worker process runs: receive (job, payload), answer (status, value).

The worker gets the snapshot's arrays once, as its start argument. Answers:
- ("ok", result dict);
- ("refused", (code, message, details)) for a `ComputeRefusalError`;
- ("failed", exception class name) for anything else (no message: it could hold data).
`None` or a closed pipe ends the loop.
"""

from __future__ import annotations

import sys
from multiprocessing.connection import Connection
from typing import Any

READY = "ready"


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


def answer(name: str, data: Any, payload: dict[str, Any]) -> tuple[str, Any]:
    from fbgc_api.compute.jobs import JOBS
    from fbgc_api.compute.refusal import ComputeRefusalError

    try:
        return "ok", JOBS[name](data, payload)
    except ComputeRefusalError as refusal:
        return "refused", (refusal.code, refusal.message, refusal.details)
    except Exception as error:  # reported by class name only
        return "failed", type(error).__name__


def worker_main(connection: Connection, data: Any) -> None:
    connection.send((READY, None))
    while True:
        try:
            message = connection.recv()
        except (EOFError, OSError):
            return
        if message is None:
            return
        name, payload = message
        connection.send(answer(name, data, payload))
