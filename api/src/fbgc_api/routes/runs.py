"""`/v1/runs`, `/v1/runs/{run_id}` and the metrics and coefficients of a run."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query
from slowapi import Limiter

from fbgc_api.compute.odds import odds_ratio
from fbgc_api.errors import ERROR_RESPONSES
from fbgc_api.routes.deps import SnapshotDep, find_run, records, run_table
from fbgc_api.schemas.common import Items
from fbgc_api.schemas.runs import CoefficientItem, MetricItem, MetricQuery, RunItem, RunQuery
from fbgc_api.settings import ApiSettings
from fbgc_api.snapshot.model import RunTables, Snapshot

router = APIRouter(tags=["runs"], responses=ERROR_RESPONSES)


def run_item(run: RunTables) -> RunItem:
    return RunItem.model_validate({**run.row, "has": run.has()})


@router.get("/v1/runs", response_model=Items[RunItem])
def runs(query: Annotated[RunQuery, Query()], snapshot: SnapshotDep) -> Items[RunItem]:
    wanted = {name: getattr(query, name) for name in ("era", "kind", "source")}
    chosen = [
        run
        for run in snapshot.runs.values()
        if all(value is None or run.row[name] == value for name, value in wanted.items())
    ]
    return Items[RunItem](items=[run_item(run) for run in chosen])


@router.get("/v1/runs/{run_id}", response_model=RunItem)
def run(run_id: str, snapshot: SnapshotDep) -> RunItem:
    return run_item(find_run(snapshot, run_id))


@router.get("/v1/runs/{run_id}/metrics", response_model=Items[MetricItem])
def metrics(
    run_id: str, query: Annotated[MetricQuery, Query()], snapshot: SnapshotDep
) -> Items[MetricItem]:
    table = run_table(snapshot, run_id, "metrics")
    if query.prefix is not None:
        table = table[table["metric"].astype(str).str.startswith(query.prefix)]
    for name in ("repeat", "fold"):
        value = getattr(query, name)
        if value is not None:
            table = table[(table[name] == value).fillna(False).astype(bool)]
    return Items[MetricItem](items=[MetricItem.model_validate(row) for row in records(table)])


def catalogue_key(snapshot: Snapshot, feature_key: str) -> str | None:
    """The 2026 key of a coefficient: itself, or the key whose legacy (2019) name it is."""
    catalogue = snapshot.data.catalogue
    if feature_key in snapshot.data.features.columns:
        return feature_key
    return catalogue.legacy_to_key().get(feature_key)


@router.get("/v1/runs/{run_id}/coefficients", response_model=Items[CoefficientItem])
def coefficients(run_id: str, snapshot: SnapshotDep) -> Items[CoefficientItem]:
    table = run_table(snapshot, run_id, "coefficients")
    items = [
        CoefficientItem.model_validate(
            {
                **row,
                "odds_ratio": None if row["estimate"] is None else odds_ratio(row["estimate"]),
                "catalogue_key": catalogue_key(snapshot, str(row["feature_key"])),
            }
        )
        for row in records(table)
    ]
    return Items[CoefficientItem](items=items)


def build(limiter: Limiter, settings: ApiSettings) -> APIRouter:
    return router
