"""`fbgc ml publish`: load results folders into the database, one transaction per run.

Checks first: synthetic runs carry only S-IDs and private runs only P-IDs; a private run goes
only to a local database (1b's `is_local_database`); every pid must already be loaded. Then,
per run: delete the run's rows, insert `model_runs` and every table, and set
`participants.split_2019` for the pids of its split. Publishing twice changes nothing.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from sqlalchemy import URL, Connection, create_engine, delete, insert, select, update

from fbgc_core.db.models import ModelRun, Participant
from fbgc_ml.publish.rows import TABLE_MODELS, run_row, split_rows, table_rows
from fbgc_ml.results.folder import RunResults
from fbgc_pipeline.load.database_load import is_local_database
from fbgc_pipeline.load.sources import PRIVATE_ID, SYNTHETIC_ID

ID_TABLES = ("predictions", "split_2019")


class PublishError(ValueError):
    """A results folder may not be published (counts and kinds only, never ids)."""


def run_pids(results: RunResults) -> set[str]:
    pids: set[str] = set()
    for name in ID_TABLES:
        if name in results.tables:
            pids |= set(results.tables[name]["pid"].astype(str))
    return pids


def check_run(results: RunResults, url: str | URL) -> None:
    private = results.run["source"] == "private"
    pattern, kind = (PRIVATE_ID, "private P-IDs") if private else (SYNTHETIC_ID, "S-IDs")
    wrong = int((~pd.Series(sorted(run_pids(results)), dtype=str).str.fullmatch(pattern)).sum())
    if wrong:
        raise PublishError(f"{results.run_id}: {wrong} participant ids are not {kind}")
    if private and not is_local_database(url):
        raise PublishError("private results publish only to a local database before launch")


def missing_participants(connection: Connection, pids: set[str]) -> int:
    known = set(connection.execute(select(Participant.pid)).scalars())
    return len(pids - known)


def write_run(connection: Connection, results: RunResults) -> dict[str, int]:
    run_id = results.run_id
    missing = missing_participants(connection, run_pids(results))
    if missing:
        raise PublishError(f"{run_id}: {missing} participants are not loaded (run fbgc load)")
    for model in TABLE_MODELS.values():
        connection.execute(delete(model).where(model.__table__.c.run_id == run_id))
    connection.execute(delete(ModelRun).where(ModelRun.run_id == run_id))
    connection.execute(insert(ModelRun), [run_row(results)])
    counts = {}
    for name, model in TABLE_MODELS.items():
        if name in results.tables:
            rows = table_rows(run_id, name, results.tables[name])
            if rows:
                connection.execute(insert(model), rows)
            counts[name] = len(rows)
    for row in split_rows(results):
        connection.execute(
            update(Participant).where(Participant.pid == row["pid"]).values(split_2019=row["split"])
        )
    counts["split_2019"] = len(split_rows(results))
    return counts


def publish_runs(url: str | URL, runs: Sequence[RunResults]) -> dict[str, dict[str, int]]:
    """Publish every run (all checks pass before anything is written)."""
    for results in runs:
        check_run(results, url)
    engine = create_engine(url, hide_parameters=True)
    summary = {}
    try:
        for results in runs:
            with engine.begin() as connection:
                summary[results.run_id] = write_run(connection, results)
    finally:
        engine.dispose()
    return summary
