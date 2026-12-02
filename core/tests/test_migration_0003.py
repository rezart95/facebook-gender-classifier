"""Migration 0003: run kind backfilled, repeats in the unique keys, 2b runs removed on downgrade.

SQLite does not enforce foreign keys unless asked, so rows here need no loaded participants.
"""

from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic import command
from sqlalchemy.exc import IntegrityError

from fbgc_core.db.migrate import alembic_config, upgrade_to_head

RUNS = ("2026-replication-synthetic-0a1b2c3d", "2026-nested_cv-synthetic-1a2b3c4d")
RUN_COLUMNS = "run_id, era, model_type, params, created_at, source"
RUN_VALUES = ":r, '2026', 'm', '{}', '2026-12-02 00:00:00', 'synthetic'"


def url_at_0002(tmp_path: Path) -> str:
    url = f"sqlite:///{(tmp_path / 'fbgc.sqlite').as_posix()}"
    command.upgrade(alembic_config(url), "0002")
    return url


def add_run(connection: sa.Connection, run_id: str, *, with_kind: bool) -> None:
    columns, values = RUN_COLUMNS, RUN_VALUES
    if with_kind:
        columns, values = f"{columns}, kind", f"{values}, :k"
    connection.execute(
        sa.text(f"insert into model_runs ({columns}) values ({values})"),
        {"r": run_id, "k": run_id.split("-")[1]},
    )
    if with_kind:
        connection.execute(
            sa.text(
                "insert into model_metrics (run_id, metric, repeat, fold, value)"
                " values (:r, 'roc_auc', 1, 2, 0.6)"
            ),
            {"r": run_id},
        )


def test_kind_is_backfilled_from_the_run_id(tmp_path: Path) -> None:
    url = url_at_0002(tmp_path)
    with sa.create_engine(url).begin() as connection:
        add_run(connection, RUNS[0], with_kind=False)
    upgrade_to_head(url)
    with sa.create_engine(url).connect() as connection:
        kind = connection.execute(sa.text("select kind from model_runs")).scalar_one()
    assert kind == "replication"


def test_a_prediction_is_unique_per_pid_repeat_and_fold(tmp_path: Path) -> None:
    url = url_at_0002(tmp_path)
    upgrade_to_head(url)
    insert = sa.text(
        "insert into predictions (run_id, pid, repeat, fold, probability)"
        " values (:r, 'S001', :repeat, 1, 0.5)"
    )
    with sa.create_engine(url).begin() as connection:
        connection.execute(insert, {"r": RUNS[1], "repeat": 0})
        connection.execute(insert, {"r": RUNS[1], "repeat": 1})
    with pytest.raises(IntegrityError), sa.create_engine(url).begin() as connection:
        connection.execute(insert, {"r": RUNS[1], "repeat": 1})


def test_a_holdout_prediction_gets_repeat_0(tmp_path: Path) -> None:
    url = url_at_0002(tmp_path)
    upgrade_to_head(url)
    with sa.create_engine(url).begin() as connection:
        connection.execute(
            sa.text("insert into predictions (run_id, pid, probability) values ('r', 'S001', 0.5)")
        )
        repeat = connection.execute(sa.text("select repeat from predictions")).scalar_one()
    assert repeat == 0


def test_downgrading_to_0002_removes_the_2b_runs(tmp_path: Path) -> None:
    url = url_at_0002(tmp_path)
    upgrade_to_head(url)
    with sa.create_engine(url).begin() as connection:
        for run_id in RUNS:
            add_run(connection, run_id, with_kind=True)
    command.downgrade(alembic_config(url), "0002")
    with sa.create_engine(url).connect() as connection:
        left = connection.execute(sa.text("select run_id from model_runs")).scalars().all()
        metrics = connection.execute(sa.text("select count(*) from model_metrics")).scalar_one()
        tables = sa.inspect(connection).get_table_names()
    assert left == [RUNS[0]] and metrics == 1
    assert "feature_importance" not in tables
    upgrade_to_head(url)
