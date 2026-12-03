"""`/v1/features/{key}/distribution` and `/v1/features/matrix`."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query
from slowapi import Limiter

from fbgc_api.compute.distribution import distribution
from fbgc_api.errors import ERROR_RESPONSES, ApiError, not_found
from fbgc_api.routes.deps import SnapshotDep, records
from fbgc_api.schemas.features import (
    MAX_MATRIX_KEYS,
    DistributionQuery,
    DistributionResponse,
    FeatureTest,
    MatrixQuery,
    MatrixResponse,
)
from fbgc_api.settings import ApiSettings
from fbgc_api.snapshot.model import Snapshot

router = APIRouter(tags=["features"], responses=ERROR_RESPONSES)


def latest_test(snapshot: Snapshot, key: str) -> FeatureTest | None:
    """The feature's row in the most recent run that has group tests."""
    for run_id, run in reversed(snapshot.runs.items()):
        table = run.tables.get("group_tests")
        if table is not None:
            rows = records(table[table["feature_key"] == key])
            if rows:
                return FeatureTest.model_validate({"run_id": run_id, **rows[0]})
    return None


@router.get("/v1/features/matrix", response_model=MatrixResponse)
def matrix(query: Annotated[MatrixQuery, Query()], snapshot: SnapshotDep) -> MatrixResponse:
    keys = query.key_list()
    if not 1 <= len(keys) <= MAX_MATRIX_KEYS or len(set(keys)) != len(keys):
        raise ApiError(422, "invalid_request", f"give 1 to {MAX_MATRIX_KEYS} distinct keys")
    unknown = len(set(keys) - set(snapshot.data.features.columns))
    if unknown:
        raise ApiError(422, "unknown_feature", f"{unknown} keys are not in the catalogue")
    people = snapshot.data.participants
    frame = snapshot.data.features[keys]
    return MatrixResponse(
        pids=list(people["pid"]),
        gender=list(people["gender"].astype(str)),
        columns={key: list(frame[key].to_numpy(dtype=float)) for key in keys},
    )


@router.get("/v1/features/{key}/distribution", response_model=DistributionResponse)
def feature_distribution(
    key: str, query: Annotated[DistributionQuery, Query()], snapshot: SnapshotDep
) -> DistributionResponse:
    if key not in snapshot.data.features.columns:
        raise not_found("feature")
    gender = snapshot.data.participants.set_index("pid")["gender"]
    body = distribution(
        snapshot.data.features[key], gender, query.transform, query.bins, query.include_values
    )
    return DistributionResponse.model_validate(
        {"key": key, **body, "group_test": latest_test(snapshot, key)}
    )


def build(limiter: Limiter, settings: ApiSettings) -> APIRouter:
    return router
