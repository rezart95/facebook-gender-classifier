"""What `fbgc ml model` and `fbgc ml stability` share: data, profile, the run summary."""

from __future__ import annotations

import math
from enum import StrEnum

from fbgc_ml.cli.common import Source, synthetic_dir
from fbgc_ml.data.analysis import AnalysisData, load_private, load_synthetic
from fbgc_ml.modern.profiles import PROFILES, Profile, ProfileName
from fbgc_ml.results.folder import RunResults
from fbgc_pipeline.anonymize.run import ANONYMIZED_DIR
from fbgc_pipeline.cli.common import private_zone

SUMMARY = ("roc_auc.mean", "balanced_accuracy.mean", "brier_skill.mean", "permutation.roc_auc.p")


class Era(StrEnum):
    NOW = "2026"
    THEN = "2019"


def load_data(source: Source) -> AnalysisData:
    if source is Source.SYNTHETIC:
        return load_synthetic(synthetic_dir())
    return load_private(private_zone().private_dir / ANONYMIZED_DIR)


def chosen_profile(source: Source, given: ProfileName | None) -> Profile:
    """full for private runs and light for synthetic ones, unless named."""
    if given is None:
        given = ProfileName.FULL if source is Source.PRIVATE else ProfileName.LIGHT
    return PROFILES[given]


def overall(results: RunResults, names: tuple[str, ...] = SUMMARY) -> dict[str, float]:
    """The run's overall metrics among `names` (aggregates only: no pid, no row)."""
    frame = results.tables["metrics"]
    rows = frame[frame["repeat"].isna() & frame["fold"].isna()]
    values = dict(zip(rows["metric"], rows["value"], strict=True))
    return {
        name: round(float(values[name]), 4)
        for name in names
        if name in values and math.isfinite(values[name])
    }
