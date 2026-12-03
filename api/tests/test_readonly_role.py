"""The read-only role (infra/sql/api_readonly_role.sql) and the start-up check, on PostgreSQL.

Runs in the CI database job, which applies the SQL and sets both URLs; skipped elsewhere.
"""

import os

import pytest
import sqlalchemy as sa
from sqlalchemy.exc import ProgrammingError

from fbgc_api.snapshot.errors import SnapshotError
from fbgc_api.snapshot.readonly import check_readonly

READER = os.environ.get("FBGC_API_TEST_DATABASE_URL")
WRITER = os.environ.get("FBGC_API_TEST_WRITER_URL")
needs_postgres = pytest.mark.skipif(
    not (READER and WRITER), reason="needs the CI database job's URLs"
)


def connect(url: str | None) -> sa.Connection:
    assert url is not None
    # NullPool: closing the connection closes it (no pooled connection left open at exit).
    return sa.create_engine(url, hide_parameters=True, poolclass=sa.NullPool).connect()


@pytest.mark.postgres
@needs_postgres
def test_the_reader_passes_the_check() -> None:
    with connect(READER) as connection:
        check_readonly(connection)


@pytest.mark.postgres
@needs_postgres
def test_the_owner_fails_the_check() -> None:
    with connect(WRITER) as connection, pytest.raises(SnapshotError, match="can change"):
        check_readonly(connection)


@pytest.mark.postgres
@needs_postgres
def test_the_reader_reads_but_cannot_write() -> None:
    with connect(READER) as connection:
        assert connection.execute(sa.text("SELECT count(*) FROM participants")).scalar_one() > 0
        with pytest.raises(ProgrammingError, match="permission denied"):
            connection.execute(sa.text("DELETE FROM model_runs"))


def test_sqlite_cannot_be_verified() -> None:
    engine = sa.create_engine("sqlite://")
    with engine.connect() as connection, pytest.raises(SnapshotError, match="on PostgreSQL"):
        check_readonly(connection)
