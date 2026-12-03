"""Shared route helpers: the loaded snapshot and pool, run lookups, rows without NaN."""

from __future__ import annotations

from typing import Annotated, Any

import pandas as pd
from fastapi import Depends, Request

from fbgc_api.compute.pool import ComputePool
from fbgc_api.errors import ApiError, not_found
from fbgc_api.snapshot.model import RunTables, Snapshot


def current_snapshot(request: Request) -> Snapshot:
    snapshot = getattr(request.app.state, "snapshot", None)
    if snapshot is None:
        raise ApiError(503, "snapshot_not_ready", "the data snapshot is not loaded yet")
    return snapshot


def current_pool(request: Request) -> ComputePool:
    pool = getattr(request.app.state, "pool", None)
    if pool is None:
        raise ApiError(503, "snapshot_not_ready", "the compute pool is not running yet")
    return pool


SnapshotDep = Annotated[Snapshot, Depends(current_snapshot)]
PoolDep = Annotated[ComputePool, Depends(current_pool)]


def find_run(snapshot: Snapshot, run_id: str) -> RunTables:
    run = snapshot.runs.get(run_id)
    if run is None:
        raise not_found("run")
    return run


def run_table(snapshot: Snapshot, run_id: str, name: str) -> pd.DataFrame:
    run = find_run(snapshot, run_id)
    if name not in run.tables:
        raise ApiError(404, "table_absent", f"this run has no {name} table")
    return run.tables[name]


def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Rows as plain dicts; NaN and NA become None (JSON null)."""
    plain = frame.astype(object).where(frame.notna(), None)
    return [{str(key): value for key, value in row.items()} for row in plain.to_dict("records")]
