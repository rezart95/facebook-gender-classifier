"""`{{catalogue:<what>}}`: counts of features in the feature catalogue (no participant data)."""

from __future__ import annotations

from fbgc_core.catalogue_model import Catalogue
from fbgc_ml.cards.placeholders import CardError


def feature_count(catalogue: Catalogue, argument: str) -> tuple[int, str]:
    features = catalogue.features
    what, _, value = argument.partition(".")
    counts = {
        "total": lambda: len(features),
        "family": lambda: sum(f.family == value for f in features),
        "origin": lambda: sum(f.origin == value for f in features),
        "families": lambda: len({f.family for f in features}),
        "legacy": lambda: sum(f.legacy_name is not None for f in features),
    }
    if what not in counts:
        raise CardError(f"unknown catalogue count {argument!r}")
    return counts[what](), f"catalogue/features.yaml: {argument.replace('.', ' ')}"
