"""Startup and shutdown: load the snapshot (or refuse to start), start and stop the pool.

A refusal is logged as one line: a `SnapshotError` with its message (counts, never ids or the
URL); any other failure (a driver's connect error can name the host and port) with its class
name only, re-raised as a `SnapshotError` without the original attached.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from fbgc_api.compute.data import ComputeData
from fbgc_api.compute.pool import ComputePool
from fbgc_api.settings import ApiSettings
from fbgc_api.snapshot.compute_view import compute_data
from fbgc_api.snapshot.errors import SnapshotError
from fbgc_api.snapshot.load import load_snapshot
from fbgc_api.snapshot.model import Snapshot

LOGGER = logging.getLogger("fbgc_api.startup")


def prepare(settings: ApiSettings) -> tuple[Snapshot, ComputeData]:
    snapshot = load_snapshot(settings)
    return snapshot, compute_data(snapshot)


async def load(settings: ApiSettings) -> tuple[Snapshot, ComputeData]:
    try:
        return await asyncio.to_thread(prepare, settings)
    except SnapshotError as error:
        LOGGER.error("refusing to start: %s", error)
        raise
    except Exception as error:
        message = f"the database could not be read ({type(error).__name__})"
        LOGGER.error("refusing to start: %s", message)
        raise SnapshotError(message) from None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: ApiSettings = app.state.settings
    snapshot, data = await load(settings)
    pool = ComputePool(data, settings.compute_workers, settings.compute_queue)
    await pool.open()  # a failed open stops what it started and fails startup
    try:
        app.state.snapshot, app.state.pool = snapshot, pool
        LOGGER.info(
            "serving %s data: %d participants, %d runs, fingerprint %s",
            snapshot.source,
            snapshot.counts["participants"],
            len(snapshot.runs),
            snapshot.fingerprint[:12],
        )
        yield
    finally:
        app.state.snapshot = app.state.pool = None
        await pool.close()
