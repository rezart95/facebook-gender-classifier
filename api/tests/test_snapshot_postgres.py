"""The snapshot on PostgreSQL as the SELECT-only role: REPEATABLE READ, read-only, guards pass.

Runs in the CI database job (FBGC_API_TEST_DATABASE_URL is the reader); skipped elsewhere.
"""

import os

import pytest
import sqlalchemy as sa

from fbgc_api.settings import ApiSettings
from fbgc_api.snapshot.load import load_snapshot, snapshot_connection

READER = os.environ.get("FBGC_API_TEST_DATABASE_URL")
pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(READER is None, reason="needs the CI database job's reader URL"),
]


def test_the_read_is_repeatable_read_and_read_only() -> None:
    assert READER is not None
    engine = sa.create_engine(READER, hide_parameters=True)
    try:
        with snapshot_connection(engine) as connection:
            isolation = connection.execute(sa.text("SHOW transaction_isolation")).scalar_one()
            read_only = connection.execute(sa.text("SHOW transaction_read_only")).scalar_one()
    finally:
        engine.dispose()
    assert (isolation, read_only) == ("repeatable read", "on")


def test_the_snapshot_loads_with_the_read_only_check() -> None:
    snapshot = load_snapshot(ApiSettings(database_url=READER, require_readonly=True))
    assert snapshot.source == "synthetic"
    assert snapshot.counts["participants"] == 367
    assert any(run.row["kind"] == "replication" for run in snapshot.runs.values())
