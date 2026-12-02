"""What a results folder may hold: one Parquet file per table, with fixed columns and dtypes.

Numbers are float64 (counts are int64; an optional fold or repeat is a nullable Int64); text is
str. A prediction's repeat is the CV repetition (0 for a holdout run); a metric's repeat and fold
are both missing on overall rows.
`check_table` refuses a frame that does not match, so `publish` never guesses.
"""

from __future__ import annotations

import re
from typing import Any, cast

import pandas as pd

TEXT = "str"
FLOAT = "float64"
COUNT = "int64"
OPTIONAL_COUNT = "Int64"

TABLES: dict[str, dict[str, str]] = {
    "metrics": {"metric": TEXT, "repeat": OPTIONAL_COUNT, "fold": OPTIONAL_COUNT, "value": FLOAT},
    "coefficients": {
        "feature_key": TEXT,
        "estimate": FLOAT,
        "std_error": FLOAT,
        "stat": FLOAT,
        "p_value": FLOAT,
    },
    "stepwise": {"step": COUNT, "action": TEXT, "feature_key": TEXT, "aic": FLOAT},
    "thresholds": {"threshold": FLOAT, "tp": COUNT, "fp": COUNT, "tn": COUNT, "fn": COUNT},
    "predictions": {"pid": TEXT, "repeat": COUNT, "fold": OPTIONAL_COUNT, "probability": FLOAT},
    "split_2019": {"pid": TEXT, "split": TEXT},
    "group_tests": {
        "feature_key": TEXT,
        "n_f": COUNT,
        "n_m": COUNT,
        "then_test": TEXT,
        **{
            name: FLOAT
            for name in (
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
            )
        },
    },
    "correlations": {"a": TEXT, "b": TEXT, "rho": FLOAT, "n": COUNT},
    "calibration": {"bin": COUNT, "mean_predicted": FLOAT, "observed": FLOAT, "n": COUNT},
    "importance": {
        "feature_key": TEXT,
        "measure": TEXT,
        "value": FLOAT,
        "lo": FLOAT,
        "hi": FLOAT,
    },
    "permutation": {"permutation": COUNT, "metric": TEXT, "value": FLOAT},
}
RUN_FIELDS = (
    "run_id",
    "era",
    "kind",
    "model_type",
    "params",
    "cv_scheme",
    "source",
    "fingerprint",
    "git_commit",
    "seed",
    "created_at",
    "mlflow_run_id",
)
ERAS = frozenset({"2019", "2026"})
SOURCES = frozenset({"synthetic", "private"})
RUN_ID = re.compile(
    "(?:{})-[a-z_]+-(?:{})-[0-9a-f]{{8}}".format("|".join(sorted(ERAS)), "|".join(sorted(SOURCES)))
)


class ResultsError(ValueError):
    """A results folder or table does not have the expected shape."""


def conform(name: str, frame: pd.DataFrame) -> pd.DataFrame:
    """The frame with exactly the schema's columns, in order, cast to the schema's dtypes."""
    schema = TABLES.get(name)
    if schema is None:
        raise ResultsError(f"unknown results table: {name}")
    missing = [column for column in schema if column not in frame.columns]
    if missing:
        raise ResultsError(f"{name}: missing columns {missing}")
    out = frame[list(schema)].copy()
    for column, dtype in schema.items():
        if dtype == TEXT:
            values = out[column].astype(object)
            out[column] = values.where(values.notna(), None)
        else:
            out[column] = out[column].astype(cast(Any, dtype))  # pandas-stubs: str dtype names
    return out.reset_index(drop=True)


def check_table(name: str, frame: pd.DataFrame) -> None:
    schema = TABLES.get(name)
    if schema is None:
        raise ResultsError(f"unknown results table: {name}")
    if list(frame.columns) != list(schema):
        raise ResultsError(f"{name}: columns {list(frame.columns)} != {list(schema)}")
    for column, dtype in schema.items():
        kind = str(frame[column].dtype)
        text_ok = dtype == TEXT and kind in {"object", "str", "string"}
        if not text_ok and kind != dtype:
            raise ResultsError(f"{name}.{column}: dtype {kind}, expected {dtype}")


def check_run(run: dict) -> None:
    missing = [name for name in RUN_FIELDS if name not in run]
    if missing:
        raise ResultsError(f"run.json misses {missing}")
    if run["era"] not in ERAS or run["source"] not in SOURCES:
        raise ResultsError("run.json has an unknown era or source")
    if not isinstance(run["run_id"], str) or not RUN_ID.fullmatch(run["run_id"]):
        raise ResultsError(f"run.json has an invalid run_id: {run['run_id']!r}")
