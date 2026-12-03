"""Load the snapshot once at startup: one connection, one consistent read, then the guards.

The read runs in one transaction, REPEATABLE READ and READ ONLY on PostgreSQL (SERIALIZABLE on
SQLite), so a publish running at the same moment cannot give a half-old, half-new snapshot. The
engine is disposed before the snapshot is built; requests never touch the database.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime

from sqlalchemy import Connection, Engine, create_engine

from fbgc_api.settings import ApiSettings
from fbgc_api.snapshot.build import build_snapshot, plain_json
from fbgc_api.snapshot.guards import (
    check_expected_source,
    check_private_clients,
    check_private_destination,
    check_runs_source,
    check_traces,
    detect_source,
)
from fbgc_api.snapshot.model import Snapshot
from fbgc_api.snapshot.readonly import check_readonly
from fbgc_api.snapshot.tables import read_tables


@contextmanager
def snapshot_connection(engine: Engine) -> Iterator[Connection]:
    if engine.dialect.name == "postgresql":
        options = {"isolation_level": "REPEATABLE READ", "postgresql_readonly": True}
    else:
        options = {"isolation_level": "SERIALIZABLE"}
    with engine.connect() as connection:
        connection.execution_options(**options)
        with connection.begin():
            yield connection


def load_snapshot(settings: ApiSettings) -> Snapshot:
    url = settings.url()
    if settings.data_source == "private":
        check_private_destination(url)  # before connecting
        check_private_clients(settings.trust_cloudflare, settings.origins())
    engine = create_engine(url, hide_parameters=True)
    try:
        with snapshot_connection(engine) as connection:
            if settings.require_readonly:
                check_readonly(connection)
            frames = read_tables(connection)
    finally:
        engine.dispose()
    source = detect_source(frames["participants"]["pid"])
    check_expected_source(source, settings.data_source)
    check_runs_source(frames["model_runs"], source)
    traces = frames["pipeline_traces"]
    check_traces(traces.assign(stages=traces["stages"].map(plain_json)))
    return build_snapshot(frames, source, datetime.now(UTC))
