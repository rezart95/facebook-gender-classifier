"""The loop a compute worker process runs: receive (job, payload), answer (status, value).

The worker gets the snapshot's arrays once, as its start argument. Answers:
- ("ok", result dict);
- ("refused", (code, message, details)) for a `ComputeRefusalError`;
- ("failed", exception class name) for anything else (no message: it could hold data).
`None` or a closed pipe ends the loop.
"""

from __future__ import annotations

from multiprocessing.connection import Connection
from typing import Any

READY = "ready"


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
