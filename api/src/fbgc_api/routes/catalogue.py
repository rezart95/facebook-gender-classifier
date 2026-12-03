"""`/v1/catalogue` (every feature, unpaginated) and the fake-profile traces."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query
from slowapi import Limiter

from fbgc_api.errors import ERROR_RESPONSES, not_found
from fbgc_api.routes.deps import SnapshotDep, records
from fbgc_api.schemas.catalogue import (
    CatalogueItem,
    CatalogueQuery,
    CatalogueResponse,
    FamilySummary,
    TraceDetail,
    TraceItem,
)
from fbgc_api.schemas.common import Items
from fbgc_api.settings import ApiSettings

router = APIRouter(tags=["catalogue"], responses=ERROR_RESPONSES)


@router.get("/v1/catalogue", response_model=CatalogueResponse)
def catalogue(
    query: Annotated[CatalogueQuery, Query()], snapshot: SnapshotDep
) -> CatalogueResponse:
    rows = snapshot.catalogue_rows
    if query.family is not None:
        rows = rows[rows["family"] == query.family]
    if query.origin is not None:
        rows = rows[rows["origin"] == query.origin]
    families = rows.groupby("family", sort=False).agg(origin=("origin", "first"), n=("key", "size"))
    return CatalogueResponse(
        items=[CatalogueItem.model_validate(row) for row in records(rows)],
        families=[
            FamilySummary(name=str(name), origin=str(row.origin), n=int(row.n))
            for name, row in families.iterrows()
        ],
    )


@router.get("/v1/traces", response_model=Items[TraceItem])
def traces(snapshot: SnapshotDep) -> Items[TraceItem]:
    return Items[TraceItem](
        items=[
            TraceItem(trace_id=trace_id, profile_label=str(trace["profile_label"]))
            for trace_id, trace in snapshot.traces.items()
        ]
    )


@router.get("/v1/traces/{trace_id}", response_model=TraceDetail)
def trace(trace_id: str, snapshot: SnapshotDep) -> TraceDetail:
    found = snapshot.traces.get(trace_id)
    if found is None:
        raise not_found("trace")
    return TraceDetail(
        trace_id=trace_id, profile_label=str(found["profile_label"]), stages=found["stages"]
    )


def build(limiter: Limiter, settings: ApiSettings) -> APIRouter:
    return router
