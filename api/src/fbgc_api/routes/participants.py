"""`/v1/participants` (filtered, paginated, ordered by pid) and `/v1/participants/{pid}`."""

from __future__ import annotations

from typing import Annotated, Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Query
from slowapi import Limiter

from fbgc_api.errors import ERROR_RESPONSES, ApiError, not_found
from fbgc_api.routes.deps import SnapshotDep, records
from fbgc_api.schemas.participants import (
    ParticipantDetail,
    ParticipantItem,
    ParticipantPage,
    ParticipantPrediction,
    ParticipantQuery,
)
from fbgc_api.settings import ApiSettings
from fbgc_api.snapshot.model import Snapshot

router = APIRouter(tags=["participants"], responses=ERROR_RESPONSES)
FILTERS = ("wave", "gender", "has_messages", "has_survey", "split_2019")


def chosen_keys(snapshot: Snapshot, query: ParticipantQuery) -> list[str]:
    catalogue = snapshot.data.catalogue
    if query.family is not None:
        keys = [spec.key for spec in catalogue.features if spec.family == query.family]
        if not keys:
            raise ApiError(422, "unknown_feature", "unknown family")
        return keys
    keys = list(dict.fromkeys(query.key_list()))  # a repeated key is served once
    unknown = len(set(keys) - set(catalogue.keys()))
    if unknown:
        raise ApiError(422, "unknown_feature", f"{unknown} keys are not in the catalogue")
    return keys


def filtered(people: pd.DataFrame, query: ParticipantQuery) -> pd.DataFrame:
    for name in FILTERS:
        value = getattr(query, name)
        if value is not None:
            people = people[people[name] == value]
    return people


@router.get("/v1/participants", response_model=ParticipantPage)
def participants(
    query: Annotated[ParticipantQuery, Query()], snapshot: SnapshotDep
) -> ParticipantPage:
    keys = chosen_keys(snapshot, query)
    people = filtered(snapshot.data.participants, query)
    page = people.iloc[query.offset : query.offset + query.limit]
    values = records(snapshot.data.features.loc[page["pid"], keys])
    items = [
        ParticipantItem(**row, values=value)
        for row, value in zip(records(page), values, strict=True)
    ]
    return ParticipantPage(items=items, total=len(people), limit=query.limit, offset=query.offset)


def predictions_of(snapshot: Snapshot, pid: str) -> list[ParticipantPrediction]:
    found = []
    for run_id, run in snapshot.runs.items():
        table = run.tables.get("predictions")
        if table is not None:
            mine = table[table["pid"] == pid].sort_values(["repeat", "fold"], na_position="last")
            for row in records(mine):
                found.append(ParticipantPrediction(run_id=run_id, **row))
    return found


@router.get("/v1/participants/{pid}", response_model=ParticipantDetail)
def participant(pid: str, snapshot: SnapshotDep) -> ParticipantDetail:
    people = snapshot.data.participants
    match = people[people["pid"] == pid]
    if match.empty:
        raise not_found("participant")
    row: dict[str, Any] = records(match)[0]
    values = snapshot.data.features.loc[pid].to_numpy(dtype=float)  # catalogue order
    grouped: dict[str, dict[str, float | None]] = {}
    for spec, value in zip(snapshot.data.catalogue.features, values, strict=True):
        grouped.setdefault(spec.family, {})[spec.key] = None if np.isnan(value) else float(value)
    return ParticipantDetail(**row, values=grouped, predictions=predictions_of(snapshot, pid))


def build(limiter: Limiter, settings: ApiSettings) -> APIRouter:
    return router
