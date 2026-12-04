"""Loading the snapshot from the seeded SQLite database, and the refusals that stop startup."""

from pathlib import Path

import pytest
import sqlalchemy as sa

from fbgc_api.settings import ApiSettings
from fbgc_api.snapshot.errors import SnapshotError
from fbgc_api.snapshot.load import load_snapshot, snapshot_connection


def settings(url: str, **overrides: object) -> ApiSettings:
    return ApiSettings.model_validate({"database_url": url, "require_readonly": False, **overrides})


def test_the_seeded_database_loads(seeded_url: str) -> None:
    snapshot = load_snapshot(settings(seeded_url))
    assert snapshot.source == "synthetic"
    assert snapshot.counts["participants"] == 367
    assert len(snapshot.fingerprint) == 64
    assert load_snapshot(settings(seeded_url)).fingerprint == snapshot.fingerprint


def test_the_read_is_one_transaction(seeded_url: str) -> None:
    engine = sa.create_engine(seeded_url)
    with snapshot_connection(engine) as connection:
        assert connection.in_transaction()
    engine.dispose()


def test_a_private_expectation_on_synthetic_data_is_refused(seeded_url: str) -> None:
    with pytest.raises(SnapshotError, match="holds synthetic data"):
        load_snapshot(settings(seeded_url, data_source="private"))


def test_private_from_a_remote_database_is_refused_before_connecting() -> None:
    remote = "postgresql+psycopg://reader:pw@db.example.org:1/fbgc"
    with pytest.raises(SnapshotError, match="local database"):
        load_snapshot(settings(remote, data_source="private"))


def test_a_role_that_cannot_be_verified_is_refused(seeded_url: str) -> None:
    with pytest.raises(SnapshotError, match="on PostgreSQL"):
        load_snapshot(settings(seeded_url, require_readonly=True))


def changed_copy(seeded_url: str, folder: Path, *statements: str) -> str:
    """A copy of the seeded database with some rows changed (the session copy stays intact)."""
    copy = folder / "changed.sqlite"
    engines = sa.create_engine(seeded_url), sa.create_engine(f"sqlite:///{copy.as_posix()}")
    source, target = (engine.raw_connection() for engine in engines)
    try:
        source.driver_connection.backup(target.driver_connection)
        with target.driver_connection as connection:
            connection.execute("PRAGMA foreign_keys = OFF")
            for statement in statements:
                connection.execute(statement)
    finally:
        source.close()
        target.close()
        for engine in engines:
            engine.dispose()
    return f"sqlite:///{copy.as_posix()}"


def test_a_trace_without_the_fake_stages_is_refused(seeded_url: str, tmp_path: Path) -> None:
    url = changed_copy(seeded_url, tmp_path, "UPDATE pipeline_traces SET stages = '[]'")
    with pytest.raises(SnapshotError, match="1 traces"):
        load_snapshot(settings(url))


def test_a_trace_not_labelled_fake_is_refused(seeded_url: str, tmp_path: Path) -> None:
    url = changed_copy(seeded_url, tmp_path, "UPDATE pipeline_traces SET profile_label = 'x'")
    with pytest.raises(SnapshotError, match="not labelled as fake profiles"):
        load_snapshot(settings(url))


def test_mixed_ids_are_refused(seeded_url: str, tmp_path: Path) -> None:
    statement = "UPDATE participants SET pid = 'P' || substr(pid, 2) WHERE pid = 'S001'"
    url = changed_copy(seeded_url, tmp_path, statement)
    with pytest.raises(SnapshotError, match="366 S-IDs, 1 P-IDs"):
        load_snapshot(settings(url))
