"""A worker imports its jobs before it says READY, so a (re)spawned worker's cold import is
outside the first job's timeout (the 2 s threshold timeout cannot kill cold workers in a loop).
"""

import asyncio
import multiprocessing
import time

import pytest

from fbgc_api.compute.pool import ComputePool
from fbgc_api.compute.worker import READY, worker_main
from fbgc_api.routes.compute import TIMEOUTS
from fbgc_api.snapshot.compute_view import compute_data
from fbgc_api.snapshot.model import Snapshot

LIMIT = TIMEOUTS["threshold"] / 4  # 0.5 s; a warm job takes a few hundredths of a second


def test_ready_is_sent_only_after_the_jobs_are_imported() -> None:
    """The READY message carries the job names, which exist only once the jobs are imported."""
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=worker_main, args=(child, {"rows": 3}), daemon=True)
    process.start()
    child.close()
    try:
        assert parent.poll(60)
        status, jobs = parent.recv()
        assert status == READY
        assert {"group_test", "threshold", "logit"} <= set(jobs)
        parent.send(None)
        process.join(10)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.kill()
            process.join(5)
        parent.close()


@pytest.mark.parametrize("job", ["threshold", "group_test"])
def test_the_first_job_after_start_is_well_inside_its_timeout(
    snapshot: Snapshot, nested_run_id: str, job: str
) -> None:
    payloads = {
        "threshold": {"run_id": nested_run_id, "threshold": 0.5},
        "group_test": {
            "feature": "msg_contacts_female_share",
            "transform": "none",
            "test": "mann_whitney",
            "resamples": 200,
        },
    }
    pool = ComputePool(compute_data(snapshot), workers=1, queue=0)
    pool.start()
    try:
        began = time.monotonic()
        result = asyncio.run(pool.run(job, payloads[job], TIMEOUTS[job]))
        elapsed = time.monotonic() - began
    finally:
        pool.stop()
    assert result
    assert elapsed < LIMIT, elapsed  # was 0.8-1.05 s with the import inside the first job
