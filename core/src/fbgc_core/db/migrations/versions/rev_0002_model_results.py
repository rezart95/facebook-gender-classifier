"""Model results for part 2a: run source, thresholds, group tests, scale correlations, uniqueness.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-01
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision: str | None = "0001"
branch_labels: str | None = None
depends_on: str | None = None

NEW_TABLES = ("scale_correlations", "group_tests", "model_thresholds")
FLOATS = ("then_stat", "then_p", "g", "g_lo", "g_hi", "rb", "rb_lo", "rb_hi", "p_mw")
ADJUSTED = ("p_holm", "p_bh", "p_holm_family", "p_bh_family")
UNIQUE = {  # table: (name, columns, a missing fold counts as one value)
    "model_metrics": ("uq_model_metrics", ["run_id", "metric", "fold"], True),
    "model_coefficients": ("uq_model_coefficients", ["run_id", "feature_key"], False),
    "predictions": ("uq_predictions", ["run_id", "pid", "fold"], True),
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


def upgrade() -> None:
    with op.batch_alter_table("model_runs") as batch:
        batch.add_column(
            sa.Column("source", sa.String(16), nullable=False, server_default="synthetic")
        )
    with op.batch_alter_table("model_coefficients") as batch:
        batch.alter_column("estimate", existing_type=sa.Float(), nullable=True)
    for table, (name, columns, nulls_equal) in UNIQUE.items():
        with op.batch_alter_table(table) as batch:
            batch.create_unique_constraint(name, columns, postgresql_nulls_not_distinct=nulls_equal)
    op.create_index("ix_predictions_pid", "predictions", ["pid"])
    op.create_index("ix_feature_values_feature_key", "feature_values", ["feature_key"])
    results_table(
        "model_thresholds",
        required("threshold", sa.Float()),
        *(required(name, sa.Integer()) for name in ("tp", "fp", "tn", "fn")),
        unique=["threshold"],
    )
    results_table(
        "group_tests",
        required("feature_key", sa.String(64)),
        required("n_f", sa.Integer()),
        required("n_m", sa.Integer()),
        required("then_test", sa.String(16)),
        *(sa.Column(name, sa.Float()) for name in (*FLOATS, *ADJUSTED)),
        unique=["feature_key"],
    )
    results_table(
        "scale_correlations",
        required("a", sa.String(64)),
        required("b", sa.String(64)),
        sa.Column("rho", sa.Float()),
        required("n", sa.Integer()),
        unique=["a", "b"],
    )


def downgrade() -> None:
    for table in NEW_TABLES:
        op.drop_table(table)
    op.drop_index("ix_feature_values_feature_key", "feature_values")
    op.drop_index("ix_predictions_pid", "predictions")
    for table, (name, _, _) in UNIQUE.items():
        with op.batch_alter_table(table) as batch:
            batch.drop_constraint(name, type_="unique")
    with op.batch_alter_table("model_coefficients") as batch:
        batch.alter_column("estimate", existing_type=sa.Float(), nullable=False)
    with op.batch_alter_table("model_runs") as batch:
        batch.drop_column("source")
