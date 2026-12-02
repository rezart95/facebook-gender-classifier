"""The jobs a compute worker can run, by name: each takes (data, payload) and returns a dict.

Only server code names a job; a client chooses a route, never a job name.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from fbgc_api.compute.refusal import ComputeRefusalError


def pause(data: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Sleep, then answer: used by the pool tests to provoke a timeout."""
    time.sleep(float(payload["seconds"]))
    return {"slept": payload["seconds"]}


def fail(data: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Raise an unexpected error: used by the pool tests."""
    raise LookupError("a message that must not cross the process boundary")


def refuse(data: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Refuse on purpose, with the payload as details: used by the pool tests."""
    raise ComputeRefusalError("refused", "refused on purpose", payload)


JOBS: dict[str, Callable[[Any, dict[str, Any]], dict[str, Any]]] = {
    "pause": pause,
    "fail": fail,
    "refuse": refuse,
}
