"""Feature sets from catalogue families, never from column-name patterns.

survey = families `survey_*`; nlp = sentiment, emotion, lexical and embedding families;
facebook = every other family; all = the union. A set keeps the catalogue order and only the
keys present in the data; `families` lists the families used (it goes into the run id).
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

from fbgc_core.catalogue_model import Catalogue

SURVEY_PREFIX = "survey_"
NLP_FAMILIES = frozenset({"nlp_sentiment", "nlp_emotion", "lexical", "embedding"})
FEATURE_SETS = ("facebook", "survey", "nlp", "all")


@dataclass(frozen=True)
class FeatureSet:
    name: str
    keys: list[str]
    families: list[str]


def set_of(family: str) -> str:
    if family.startswith(SURVEY_PREFIX):
        return "survey"
    return "nlp" if family in NLP_FAMILIES else "facebook"


def feature_set(name: str, catalogue: Catalogue, present: Collection[str]) -> FeatureSet:
    if name not in FEATURE_SETS:
        raise ValueError(f"unknown feature set: {name}")
    available = set(present)
    specs = [
        spec
        for spec in catalogue.features
        if spec.key in available and (name == "all" or set_of(spec.family) == name)
    ]
    families = list(dict.fromkeys(spec.family for spec in specs))
    return FeatureSet(name, [spec.key for spec in specs], families)
