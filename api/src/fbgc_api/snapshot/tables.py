"""Read every table the API serves, once, as DataFrames with named columns.

Tables are taken from the shared SQLAlchemy metadata by name and read column by column, so a
renamed or missing column fails at startup, not in a request. `repeat` (predictions,
model_metrics), `model_runs.kind` and the three 2026 tables come from 2b's migration 0003.
Results tables are ordered so that `id` order (the order publish wrote them) is kept.
"""

from __future__ import annotations

import pandas as pd
from sqlalchemy import Connection, select

from fbgc_core.db.models import Base

RESULTS = ("run_id",)
COLUMNS: dict[str, tuple[str, ...]] = {
    "participants": (
        "pid",
        "wave",
        "gender",
        "age_band",
        "relationship",
        "has_messages",
        "has_survey",
        "split_2019",
    ),
    "feature_catalogue": (
        "key",
        "family",
        "origin",
        "unit",
        "dtype",
        "description_en",
        "description_it",
        "legacy_name",
        "display_order",
    ),
    "feature_values": ("pid", "feature_key", "value"),
    "pipeline_traces": ("trace_id", "profile_label", "stages"),
    "model_runs": (
        "run_id",
        "era",
        "kind",
        "model_type",
        "params",
        "cv_scheme",
        "created_at",
        "source",
    ),
    "model_metrics": (*RESULTS, "metric", "repeat", "fold", "value"),
    "model_coefficients": (*RESULTS, "feature_key", "estimate", "std_error", "stat", "p_value"),
    "stepwise_trace": (*RESULTS, "step", "action", "feature_key", "aic"),
    "model_thresholds": (*RESULTS, "threshold", "tp", "fp", "tn", "fn"),
    "predictions": (*RESULTS, "pid", "repeat", "fold", "probability"),
    "group_tests": (
        *RESULTS,
        "feature_key",
        "n_f",
        "n_m",
        "then_test",
        "then_stat",
        "then_p",
        "g",
        "g_lo",
        "g_hi",
        "rb",
        "rb_lo",
        "rb_hi",
        "p_mw",
        "p_holm",
        "p_bh",
        "p_holm_family",
        "p_bh_family",
    ),
    "scale_correlations": (*RESULTS, "a", "b", "rho", "n"),
    "calibration_bins": (*RESULTS, "bin", "mean_predicted", "observed", "n"),
    "feature_importance": (*RESULTS, "feature_key", "measure", "value", "lo", "hi"),
    "permutation_scores": (*RESULTS, "permutation", "metric", "value"),
}
ORDER: dict[str, tuple[str, ...]] = {
    "participants": ("pid",),
    "feature_catalogue": ("display_order",),
    "feature_values": ("pid", "feature_key"),
    "pipeline_traces": ("trace_id",),
    "model_runs": ("created_at", "run_id"),
    "stepwise_trace": ("run_id", "step"),
}


def read_table(connection: Connection, name: str) -> pd.DataFrame:
    table = Base.metadata.tables[name]
    columns = COLUMNS[name]
    order = ORDER.get(name, ("id",))
    query = select(*(table.c[column] for column in columns)).order_by(
        *(table.c[column] for column in order)
    )
    rows = connection.execute(query).all()
    return pd.DataFrame([tuple(row) for row in rows], columns=list(columns))


def read_tables(connection: Connection) -> dict[str, pd.DataFrame]:
    return {name: read_table(connection, name) for name in COLUMNS}
