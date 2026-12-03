"""Feature sets from catalogue families, and the one shared population."""

import pandas as pd
import pytest

from fbgc_core.catalogue import default_catalogue
from fbgc_core.catalogue_model import Catalogue, FeatureSpec
from fbgc_ml.data.analysis import AnalysisData
from fbgc_ml.modern.feature_sets import feature_set
from fbgc_ml.modern.population import study_population


def spec(key: str, family: str) -> FeatureSpec:
    origin = "survey" if family.startswith("survey_") else "2019"
    return FeatureSpec(
        key=key, family=family, origin=origin, unit="items", description_en="x", description_it="x"
    )


TOY = Catalogue(
    version=1,
    features=(
        spec("msg_a", "messages"),
        spec("scale_b", "survey_big_five"),
        spec("tone_c", "nlp_sentiment"),
        spec("wall_d", "wall"),
    ),
)


def test_sets_follow_families_and_keep_catalogue_order() -> None:
    present = ["wall_d", "scale_b", "msg_a"]
    assert feature_set("facebook", TOY, present).keys == ["msg_a", "wall_d"]
    assert feature_set("survey", TOY, present).families == ["survey_big_five"]
    assert feature_set("all", TOY, present).keys == ["msg_a", "scale_b", "wall_d"]
    empty = feature_set("nlp", TOY, present)
    assert empty.keys == [] and empty.families == []
    assert feature_set("nlp", TOY, [*present, "tone_c"]).keys == ["tone_c"]
    with pytest.raises(ValueError, match="unknown feature set"):
        feature_set("text", TOY, present)


def test_the_catalogue_gives_539_facebook_and_38_survey_features() -> None:
    catalogue = default_catalogue()
    keys = catalogue.keys()
    assert len(feature_set("facebook", catalogue, keys).keys) == 539
    assert len(feature_set("facebook", catalogue, keys).families) == 8
    assert len(feature_set("survey", catalogue, keys).keys) == 38
    assert len(feature_set("all", catalogue, keys).keys) == 577
    assert feature_set("nlp", catalogue, keys).keys == []


def test_the_population_keeps_m_and_f_with_a_survey() -> None:
    people = pd.DataFrame(
        {
            "pid": ["S001", "S002", "S003", "S004", "S005"],
            "gender": ["M", "F", "F", "X", "M"],
            "has_survey": [True, True, False, True, True],
        }
    )
    features = pd.DataFrame({"msg_a": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=people["pid"])
    population = study_population(AnalysisData(people, features, TOY, "synthetic"))
    assert population.features.index.tolist() == ["S001", "S002", "S005"]
    assert population.y.tolist() == [1, 0, 1]
    assert population.metrics() == {
        "population.n": 3.0,
        "population.n_m": 2.0,
        "population.excluded": 2.0,
    }
