"""The three live computations, each limited per client and run in the pool under a timeout.

Every feature key and run id is checked against the snapshot before a job reaches the pool: an
unknown one would fail inside the worker (a bare 500) instead of a clean 404 or 422. The request
schemas keep `transform`, `test` and `rows` to their Literals, so the jobs never see other names.

No `from __future__ import annotations` here: slowapi wraps each endpoint, and FastAPI resolves
string annotations in the wrapper's module, where these names do not exist.
"""

import logging

from fastapi import APIRouter, Request, Response
from slowapi import Limiter

from fbgc_api.compute.pool import (
    ComputeBusyError,
    ComputeFailedError,
    ComputePool,
    ComputeTimeoutError,
)
from fbgc_api.compute.refusal import ComputeRefusalError
from fbgc_api.errors import ERROR_RESPONSES, ApiError
from fbgc_api.routes.deps import PoolDep, SnapshotDep, find_run
from fbgc_api.schemas.compute import GroupTestRequest, LogitRequest, ThresholdRequest
from fbgc_api.schemas.compute_results import GroupTestResult, LogitResult, ThresholdResult
from fbgc_api.settings import ApiSettings
from fbgc_api.snapshot.model import Snapshot

LOGGER = logging.getLogger("fbgc_api.compute")
TIMEOUTS = {"group_test": 5.0, "threshold": 2.0, "logit": 10.0}  # seconds


async def dispatch(pool: ComputePool, name: str, payload: dict) -> dict:
    try:
        return await pool.run(name, payload, TIMEOUTS[name])
    except ComputeRefusalError as refusal:
        raise ApiError(422, refusal.code, refusal.message, refusal.details) from None
    except ComputeBusyError:
        raise ApiError(503, "compute_busy", "the compute queue is full; retry later") from None
    except ComputeTimeoutError:
        raise ApiError(504, "compute_timeout", "the computation took too long") from None
    except ComputeFailedError as failure:  # its message is an exception class name, no data
        LOGGER.error("compute job %s failed: %s", name, failure)
        raise ApiError(500, "internal", "internal error") from None


def require_features(snapshot: Snapshot, keys: list[str]) -> None:
    unknown = len(set(keys) - set(snapshot.data.features.columns))
    if unknown:
        raise ApiError(422, "unknown_feature", f"{unknown} features are not in the catalogue")


def build(limiter: Limiter, settings: ApiSettings) -> APIRouter:
    router = APIRouter(tags=["compute"], responses=ERROR_RESPONSES)

    @router.post("/v1/compute/group-test", response_model=GroupTestResult)
    @limiter.limit(settings.group_test_limit)
    async def group_test(
        request: Request,
        response: Response,
        body: GroupTestRequest,
        snapshot: SnapshotDep,
        pool: PoolDep,
    ) -> GroupTestResult:
        require_features(snapshot, [body.feature])
        result = await dispatch(pool, "group_test", body.model_dump())
        return GroupTestResult.model_validate(result)

    @router.post("/v1/compute/threshold", response_model=ThresholdResult)
    @limiter.limit(settings.threshold_limit)
    async def threshold(
        request: Request,
        response: Response,
        body: ThresholdRequest,
        snapshot: SnapshotDep,
        pool: PoolDep,
    ) -> ThresholdResult:
        if "predictions" not in find_run(snapshot, body.run_id).tables:  # 404 if unknown
            raise ApiError(422, "run_has_no_predictions", "this run stored no predictions")
        result = await dispatch(pool, "threshold", body.model_dump())
        return ThresholdResult.model_validate(result)

    @router.post("/v1/compute/logit", response_model=LogitResult)
    @limiter.limit(settings.logit_limit)
    async def logit(
        request: Request,
        response: Response,
        body: LogitRequest,
        snapshot: SnapshotDep,
        pool: PoolDep,
    ) -> LogitResult:
        require_features(snapshot, body.features)
        result = await dispatch(pool, "logit", body.model_dump())
        return LogitResult.model_validate(result)

    return router
