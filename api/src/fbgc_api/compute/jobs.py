"""The jobs a compute worker can run, by name: each takes (data, payload) and returns a dict.

Only server code names a job; a client chooses a route, never a job name. Payloads are the
validated request bodies (`model_dump()`), so keys and ranges are already checked.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from fbgc_api.compute.data import LABEL, ComputeData
from fbgc_api.compute.group_test import group_test as group_test_report
from fbgc_api.compute.logit import logit_report
from fbgc_api.compute.refusal import ComputeRefusalError
from fbgc_api.compute.threshold import threshold_report

TRAIN_2019 = "train_2019"


def group_test(data: ComputeData, payload: dict[str, Any]) -> dict[str, Any]:
    key = payload["feature"]
    return group_test_report(
        key,
        data.frame[key],
        data.label(),
        payload["transform"],
        payload["test"],
        payload["resamples"],
    )


def threshold(data: ComputeData, payload: dict[str, Any]) -> dict[str, Any]:
    run_id = payload["run_id"]
    report = threshold_report(data.predictions[run_id], data.label(), payload["threshold"])
    return {"run_id": run_id, "evaluation": data.evaluations[run_id], **report}


def logit(data: ComputeData, payload: dict[str, Any]) -> dict[str, Any]:
    features = list(payload["features"])
    frame = data.frame[[*features, LABEL]]
    if payload["rows"] == TRAIN_2019:
        frame = frame[(data.split.reindex(frame.index) == "train").to_numpy()]
    return {"rows": payload["rows"], **logit_report(frame, features, payload["cv_folds"])}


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
    "group_test": group_test,
    "threshold": threshold,
    "logit": logit,
    "pause": pause,
    "fail": fail,
    "refuse": refuse,
}
