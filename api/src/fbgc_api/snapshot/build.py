"""From the tables read at startup to the frozen `Snapshot`.

- The catalogue is rebuilt from `feature_catalogue` (the image carries no catalogue file); the
  database keeps no catalogue version, so it is 0.
- `data` is the `AnalysisData` the `fbgc_ml` functions take: participants sorted by pid, one
  float64 column per catalogue key in display order, NaN where no value is stored.
- Each run gets its results tables (only the non-empty ones), keyed by their API names.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from fbgc_api.snapshot.fingerprint import fingerprint
from fbgc_api.snapshot.model import RESULT_TABLES, RunTables, Snapshot
from fbgc_core.catalogue_model import Catalogue, FeatureSpec
from fbgc_ml.data.analysis import AnalysisData

SPEC_FIELDS = ("key", "family", "origin", "unit", "dtype", "description_en", "description_it")
OPTIONAL_INTS = {"fold", "repeat"}


def catalogue_from(rows: pd.DataFrame) -> Catalogue:
    features = tuple(
        FeatureSpec(
            **{name: row[name] for name in SPEC_FIELDS},
            legacy_name=row["legacy_name"] if isinstance(row["legacy_name"], str) else None,
        )
        for row in rows.to_dict("records")
    )
    return Catalogue(version=0, features=features)


def participants_from(rows: pd.DataFrame) -> pd.DataFrame:
    people = rows.sort_values("pid").reset_index(drop=True)
    people["split_2019"] = people["split_2019"].astype(object).where(people["split_2019"].notna())
    return people.astype({"wave": "int64", "has_messages": bool, "has_survey": bool})


def features_from(values: pd.DataFrame, pids: pd.Series, keys: list[str]) -> pd.DataFrame:
    wide = values.pivot(index="pid", columns="feature_key", values="value")
    wide.columns.name = None
    return wide.reindex(index=pd.Index(pids, name="pid"), columns=keys).astype(np.float64)


def plain_json(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


def plain(value: Any) -> Any:
    """None for a missing scalar (pandas turns a NULL text into NaN), the value otherwise."""
    missing = value is None or value is pd.NA or value is pd.NaT
    return None if missing or (isinstance(value, float) and np.isnan(value)) else value


def run_tables(frames: Mapping[str, pd.DataFrame], runs: pd.DataFrame) -> dict[str, RunTables]:
    grouped = {
        name: dict(tuple(frames[table].groupby("run_id", sort=False)))
        for name, table in RESULT_TABLES.items()
    }
    out = {}
    for record in runs.to_dict("records"):
        row = {str(key): plain(value) for key, value in record.items()}
        run_id = str(row["run_id"])
        tables = {}
        for name, by_run in grouped.items():
            if run_id in by_run:
                frame = by_run[run_id].drop(columns="run_id").reset_index(drop=True)
                for column in OPTIONAL_INTS & set(frame.columns):
                    frame[column] = frame[column].astype("Int64")
                tables[name] = frame
        row["params"] = plain_json(row["params"])
        out[run_id] = RunTables(row=row, tables=tables)
    return out


def build_snapshot(
    frames: Mapping[str, pd.DataFrame], source: str, loaded_at: datetime
) -> Snapshot:
    catalogue = catalogue_from(frames["feature_catalogue"])
    people = participants_from(frames["participants"])
    features = features_from(frames["feature_values"], people["pid"], catalogue.keys())
    traces = {
        str(row["trace_id"]): {
            "profile_label": row["profile_label"],
            "stages": plain_json(row["stages"]),
        }
        for row in frames["pipeline_traces"].to_dict("records")
    }
    return Snapshot(
        data=AnalysisData(people, features, catalogue, source),
        catalogue_rows=frames["feature_catalogue"].reset_index(drop=True),
        runs=run_tables(frames, frames["model_runs"]),
        traces=traces,
        source=source,
        fingerprint=fingerprint(frames),
        loaded_at=loaded_at,
        counts={name: len(frame) for name, frame in frames.items()},
    )
