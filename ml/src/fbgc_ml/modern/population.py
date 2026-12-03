"""The one population every 2026 model and feature set shares (paired comparisons).

Participants with gender M or F and a survey record. y is 1 for M, 0 for F (the 2019 coding).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fbgc_core.catalogue_model import Catalogue
from fbgc_ml.data.analysis import AnalysisData

RULE = "gender M or F and has_survey"


@dataclass(frozen=True)
class Population:
    features: pd.DataFrame  # index pid, catalogue order
    y: np.ndarray  # int64, 1 = M
    excluded: int
    source: str
    catalogue: Catalogue

    def metrics(self) -> dict[str, float]:
        return {
            "population.n": float(len(self.y)),
            "population.n_m": float(self.y.sum()),
            "population.excluded": float(self.excluded),
        }


def study_population(data: AnalysisData) -> Population:
    people = data.participants.set_index("pid")
    survey = people["has_survey"].astype("boolean").fillna(False).astype(bool)
    keep = people["gender"].isin(["M", "F"]) & survey
    pids = people.index[keep.to_numpy()]
    y = (people.loc[pids, "gender"] == "M").to_numpy().astype(np.int64)
    features = data.features.loc[pids]
    return Population(features, y, int((~keep).sum()), data.source, data.catalogue)
