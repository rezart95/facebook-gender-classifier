"""Startup and shutdown: load the snapshot (or refuse to start), start and stop the pool.

A refusal is logged as one line: a `SnapshotError` with its message (counts, never ids or the
URL); any other failure (a driver's connect error can name the host and port) with its class
name only, re-raised as a `SnapshotError` without the original attached. A missing DATABASE_URL,
a failed database read and a failed compute view each have their own message. The pool is
closed whatever happens once it exists, also when its start fails or is cancelled.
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
    if settings.database_url is None:
        raise SnapshotError("DATABASE_URL is not set")
    try:
        snapshot = load_snapshot(settings)
    except SnapshotError:
        raise
    except Exception as error:
        raise SnapshotError(f"the database could not be read ({type(error).__name__})") from None
    try:
        return snapshot, compute_data(snapshot)
    except SnapshotError:
        raise
    except Exception as error:
        message = f"the compute view could not be built ({type(error).__name__})"
        raise SnapshotError(message) from None


async def load(settings: ApiSettings) -> tuple[Snapshot, ComputeData]:
    try:
        return await asyncio.to_thread(prepare, settings)
    except SnapshotError as error:
        LOGGER.error("refusing to start: %s", error)
        raise


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: ApiSettings = app.state.settings
    snapshot, data = await load(settings)
    pool = ComputePool(data, settings.compute_workers, settings.compute_queue)
    try:
        await pool.open()  # a failed or cancelled open still reaches the close below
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
