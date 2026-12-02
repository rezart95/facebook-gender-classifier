"""The analysis frame: participants, their wide feature matrix and the catalogue.

- `load_synthetic(data/synthetic)`: the committed synthetic deck (S-IDs).
- `load_private(FBGC_PRIVATE_DIR/anonymized)`: the anonymized tables (P-IDs), from
  `participants.parquet` and the long `features_long.parquet`.
Features are float64 columns in catalogue order, indexed by pid; a missing value is NaN.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fbgc_core.catalogue import default_catalogue
from fbgc_core.catalogue_model import Catalogue
from fbgc_pipeline.load.sources import PRIVATE_ID, SYNTHETIC_ID

LABEL_MALE = "M"


class AnalysisDataError(ValueError):
    """The analysis inputs are missing or inconsistent."""


@dataclass(frozen=True)
class AnalysisData:
    participants: pd.DataFrame  # one row per pid, sorted by pid
    features: pd.DataFrame  # index pid, one float64 column per catalogue key present
    catalogue: Catalogue
    source: str  # "synthetic" or "private"

    def label(self) -> pd.Series:
        """1.0 for M, 0.0 for F, NaN otherwise (the 2019 coding: M = 1)."""
        gender = self.participants.set_index("pid")["gender"]
        return gender.map({LABEL_MALE: 1.0, "F": 0.0}).astype("float64")

    def frame(self) -> pd.DataFrame:
        """Features plus the label column `y`, one row per participant."""
        return self.features.join(self.label().rename("y"), how="left")


def _ordered(wide: pd.DataFrame, catalogue: Catalogue) -> pd.DataFrame:
    known = catalogue.keys()
    unknown = sorted(set(wide.columns) - set(known))
    if unknown:
        raise AnalysisDataError(f"{len(unknown)} feature columns are not in the catalogue")
    return wide[[key for key in known if key in wide.columns]].astype(np.float64)


def _require_ids(pids: pd.Series, pattern: str, kind: str) -> None:
    wrong = int((~pids.astype(str).str.fullmatch(pattern)).sum())
    if wrong:
        raise AnalysisDataError(f"{wrong} participant ids are not {kind}")


def load_synthetic(folder: Path, catalogue: Catalogue | None = None) -> AnalysisData:
    if catalogue is None:
        catalogue = default_catalogue()
    people = pd.read_csv(folder / "participants.csv", dtype={"pid": str, "gender": str})
    wide = pd.read_parquet(folder / "features.parquet").set_index("pid")
    _require_ids(people["pid"], SYNTHETIC_ID, "synthetic S-IDs")
    people = people.sort_values("pid").reset_index(drop=True)
    features = _ordered(wide, catalogue).reindex(people["pid"])
    return AnalysisData(people, features, catalogue, "synthetic")


def load_private(folder: Path, catalogue: Catalogue | None = None) -> AnalysisData:
    if catalogue is None:
        catalogue = default_catalogue()
    people = pd.read_parquet(folder / "participants.parquet")
    long = pd.read_parquet(folder / "features_long.parquet")
    _require_ids(pd.concat([people["pid"], long["pid"]]), PRIVATE_ID, "private P-IDs")
    people = people.sort_values("pid").reset_index(drop=True)
    wide = long.pivot(index="pid", columns="feature_key", values="value")
    wide.columns.name = None
    features = _ordered(wide, catalogue).reindex(people["pid"])
    return AnalysisData(people, features, catalogue, "private")
