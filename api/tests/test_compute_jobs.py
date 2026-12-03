"""The named jobs on a small ComputeData, directly and through a pool worker."""

import asyncio

import numpy as np
import pandas as pd
import pytest

from fbgc_api.compute.data import ComputeData
from fbgc_api.compute.jobs import group_test, logit, threshold
from fbgc_api.compute.pool import ComputePool
from fbgc_api.compute.refusal import ComputeRefusalError


def small_data() -> ComputeData:
    rng = np.random.default_rng(11)
    pids = [f"S{i:03d}" for i in range(1, 121)]
    a = rng.normal(size=120)
    y = (rng.random(120) < 1 / (1 + np.exp(-(2 * a - 1)))).astype(float)
    frame = pd.DataFrame({"msg_count": a, "msg_chars_mean": rng.normal(size=120), "y": y}, pids)
    split = pd.Series(["train"] * 90 + ["test"] * 30, index=pids)
    test = pids[90:]
    predictions = pd.DataFrame(
        {"pid": test, "repeat": 0, "fold": None, "probability": rng.random(30)}
    )
    return ComputeData(frame, split, {"run-a": predictions}, {"run-a": "holdout"})


def test_group_test_job() -> None:
    payload = {"feature": "msg_count", "transform": "none", "test": "auto", "resamples": 200}
    out = group_test(small_data(), payload)
    assert out["feature"] == "msg_count" and out["n_m"] + out["n_f"] == 120


def test_threshold_job_names_the_run_and_its_evaluation() -> None:
    out = threshold(small_data(), {"run_id": "run-a", "threshold": 0.5})
    assert out["run_id"] == "run-a" and out["evaluation"] == "holdout"
    assert out["n"] == 30


def test_logit_job_on_the_training_rows() -> None:
    payload = {"features": ["msg_count"], "rows": "train_2019", "cv_folds": 0}
    out = logit(small_data(), payload)
    assert out["rows"] == "train_2019" and out["n_used"] == 90
    assert logit(small_data(), {**payload, "rows": "all"})["n_used"] == 120


def run_in_pool(data: ComputeData, name: str, payload: dict) -> dict:
    pool = ComputePool(data, workers=1, queue=0)
    pool.start()
    try:
        return asyncio.run(pool.run(name, payload, 30.0))
    finally:
        pool.stop()


def test_a_job_runs_in_a_worker_on_its_data() -> None:
    payload = {"features": ["msg_count"], "rows": "all", "cv_folds": 3}
    assert run_in_pool(small_data(), "logit", payload)["cv"]["folds"] == 3


def test_a_refusal_crosses_the_process_boundary() -> None:
    data = small_data()
    negative = ComputeData(data.frame.assign(msg_count=-1.0), data.split, {}, {})
    payload = {"feature": "msg_count", "transform": "log", "test": "auto", "resamples": 200}
    with pytest.raises(ComputeRefusalError) as caught:
        run_in_pool(negative, "group_test", payload)
    assert caught.value.code == "not_testable"
    assert caught.value.details == {"n_m": 0, "n_f": 0}
