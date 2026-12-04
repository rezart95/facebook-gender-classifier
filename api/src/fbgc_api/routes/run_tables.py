"""The other stored tables of a run: stepwise, thresholds, group tests, correlations, and 2b's
calibration bins, feature importance and permutation scores. A run without the table -> 404
`table_absent`."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query
from pydantic import BaseModel
from slowapi import Limiter

from fbgc_api.errors import ERROR_RESPONSES
from fbgc_api.routes.deps import SnapshotDep, records, run_table
from fbgc_api.schemas.common import Items
from fbgc_api.schemas.runs import (
    CalibrationItem,
    CorrelationItem,
    GroupTestItem,
    GroupTestQuery,
    ImportanceItem,
    PermutationItem,
    StepItem,
    ThresholdItem,
)
from fbgc_api.settings import ApiSettings
from fbgc_api.snapshot.model import Snapshot

router = APIRouter(tags=["runs"], responses=ERROR_RESPONSES)


def items[M: BaseModel](snapshot: Snapshot, run_id: str, name: str, model: type[M]) -> Items[M]:
    rows = records(run_table(snapshot, run_id, name))
    return Items[model](items=[model.model_validate(row) for row in rows])


@router.get("/v1/runs/{run_id}/stepwise", response_model=Items[StepItem])
def stepwise(run_id: str, snapshot: SnapshotDep) -> Items[StepItem]:
    return items(snapshot, run_id, "stepwise", StepItem)


@router.get("/v1/runs/{run_id}/thresholds", response_model=Items[ThresholdItem])
def thresholds(run_id: str, snapshot: SnapshotDep) -> Items[ThresholdItem]:
    return items(snapshot, run_id, "thresholds", ThresholdItem)


@router.get("/v1/runs/{run_id}/correlations", response_model=Items[CorrelationItem])
def correlations(run_id: str, snapshot: SnapshotDep) -> Items[CorrelationItem]:
    return items(snapshot, run_id, "correlations", CorrelationItem)


@router.get("/v1/runs/{run_id}/calibration", response_model=Items[CalibrationItem])
def calibration(run_id: str, snapshot: SnapshotDep) -> Items[CalibrationItem]:
    return items(snapshot, run_id, "calibration", CalibrationItem)


@router.get("/v1/runs/{run_id}/importance", response_model=Items[ImportanceItem])
def importance(run_id: str, snapshot: SnapshotDep) -> Items[ImportanceItem]:
    return items(snapshot, run_id, "importance", ImportanceItem)


@router.get("/v1/runs/{run_id}/permutation", response_model=Items[PermutationItem])
def permutation(run_id: str, snapshot: SnapshotDep) -> Items[PermutationItem]:
    return items(snapshot, run_id, "permutation", PermutationItem)


@router.get("/v1/runs/{run_id}/group-tests", response_model=Items[GroupTestItem])
def group_tests(
    run_id: str, query: Annotated[GroupTestQuery, Query()], snapshot: SnapshotDep
) -> Items[GroupTestItem]:
    families = {spec.key: spec.family for spec in snapshot.data.catalogue.features}
    table = run_table(snapshot, run_id, "group_tests")
    table = table.assign(family=table["feature_key"].map(families))
    if query.family is not None:
        table = table[table["family"] == query.family]
    if query.sort == "p_bh":
        table = table.sort_values(["p_bh", "feature_key"], na_position="last")
    elif query.sort == "abs_g":
        order = table["g"].abs().rank(ascending=False, method="min", na_option="bottom")
        table = (
            table.assign(order=order).sort_values(["order", "feature_key"]).drop(columns="order")
        )
    else:
        table = table.sort_values("feature_key")
    return Items[GroupTestItem](items=[GroupTestItem.model_validate(r) for r in records(table)])


def build(limiter: Limiter, settings: ApiSettings) -> APIRouter:
    return router
