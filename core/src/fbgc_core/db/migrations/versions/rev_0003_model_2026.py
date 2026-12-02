"""The 2026 model (part 2b): run kind, CV repetitions, calibration, importance, permutations.

`model_runs.kind` is backfilled from the run id (`<era>-<kind>-<source>-<hash>`);
`predictions.repeat` (0 for holdout runs) and `model_metrics.repeat` (NULL on overall rows)
join their unique keys. Downgrading deletes the runs 0002 cannot hold (nested_cv, stability).

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-02
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision: str | None = "0002"
branch_labels: str | None = None
depends_on: str | None = None

NEW_TABLES = ("permutation_scores", "feature_importance", "calibration_bins")
NEW_KINDS = ("nested_cv", "stability")
RESULT_TABLES = (
    "model_metrics",
    "model_coefficients",
    "predictions",
    "stepwise_trace",
    "model_thresholds",
    "group_tests",
    "scale_correlations",
)
REPEATED = {  # table: (unique name, columns without repeat, repeat column)
    "predictions": (
        "uq_predictions",
        ["run_id", "pid", "fold"],
        sa.Column("repeat", sa.Integer(), nullable=False, server_default="0"),
    ),
    "model_metrics": (
        "uq_model_metrics",
        ["run_id", "metric", "fold"],
        sa.Column("repeat", sa.Integer(), nullable=True),
    ),
}


def results_table(name: str, *columns: sa.Column, unique: list[str]) -> None:
    op.create_table(
        name,
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("run_id", sa.String(64), sa.ForeignKey("model_runs.run_id"), nullable=False),
        *columns,
        sa.UniqueConstraint("run_id", *unique, name=f"uq_{name}"),
    )


def required(name: str, kind: sa.types.TypeEngine) -> sa.Column:
    return sa.Column(name, kind, nullable=False)


def backfill_kind() -> None:
    runs = sa.table("model_runs", sa.column("run_id", sa.String()), sa.column("kind", sa.String()))
    bind = op.get_bind()
    for run_id in bind.execute(sa.select(runs.c.run_id)).scalars().all():
        kind = str(run_id).split("-")[1]
        bind.execute(sa.update(runs).where(runs.c.run_id == run_id).values(kind=kind))


def upgrade() -> None:
    with op.batch_alter_table("model_runs") as batch:
        batch.add_column(sa.Column("kind", sa.String(32), nullable=True))
    backfill_kind()
    with op.batch_alter_table("model_runs") as batch:
        batch.alter_column("kind", existing_type=sa.String(32), nullable=False)
    for table, (name, columns, repeat) in REPEATED.items():
        with op.batch_alter_table(table) as batch:
            batch.drop_constraint(name, type_="unique")
            batch.add_column(repeat)
            batch.create_unique_constraint(
                name, [*columns[:-1], "repeat", columns[-1]], postgresql_nulls_not_distinct=True
            )
    results_table(
        "calibration_bins",
        required("bin", sa.Integer()),
        required("mean_predicted", sa.Float()),
        required("observed", sa.Float()),
        required("n", sa.Integer()),
        unique=["bin"],
    )
    results_table(
        "feature_importance",
        required("feature_key", sa.String(64)),
        required("measure", sa.String(32)),
        *(sa.Column(name, sa.Float()) for name in ("value", "lo", "hi")),
        unique=["feature_key", "measure"],
    )
    op.create_index("ix_feature_importance_feature_key", "feature_importance", ["feature_key"])
    results_table(
        "permutation_scores",
        required("permutation", sa.Integer()),
        required("metric", sa.String(64)),
        sa.Column("value", sa.Float()),
        unique=["permutation", "metric"],
    )


def delete_new_runs() -> None:
    runs = sa.table("model_runs", sa.column("run_id", sa.String()), sa.column("kind", sa.String()))
    new = sa.select(runs.c.run_id).where(runs.c.kind.in_(NEW_KINDS))
    bind = op.get_bind()
    for name in RESULT_TABLES:
        table = sa.table(name, sa.column("run_id", sa.String()))
        bind.execute(sa.delete(table).where(table.c.run_id.in_(new)))
    bind.execute(sa.delete(runs).where(runs.c.kind.in_(NEW_KINDS)))


def downgrade() -> None:
    op.drop_index("ix_feature_importance_feature_key", "feature_importance")
    for table in NEW_TABLES:
        op.drop_table(table)
    delete_new_runs()
    for table, (name, columns, _) in REPEATED.items():
        with op.batch_alter_table(table) as batch:
            batch.drop_constraint(name, type_="unique")
            batch.drop_column("repeat")
            batch.create_unique_constraint(name, columns, postgresql_nulls_not_distinct=True)
    with op.batch_alter_table("model_runs") as batch:
        batch.drop_column("kind")
