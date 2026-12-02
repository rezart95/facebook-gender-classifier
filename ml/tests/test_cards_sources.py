"""Resolving placeholders from each source: constants, facts, runs, 2b rows, counts, calc."""

import pandas as pd
import pytest

from fbgc_core.catalogue import default_catalogue
from fbgc_ml.cards.placeholders import CardError, placeholders
from fbgc_ml.cards.resolver import NOT_SUPPLIED, SYNTHETIC_NA, CardSources
from fbgc_ml.cards.runs import Run
from fbgc_ml.cards.sources_2026 import PENDING_2B, metric_name

RECORD = {
    "run_id": "2026-replication-synthetic-0a1b2c3d",
    "fingerprint": "f" * 64,
    "git_commit": "c" * 40,
}
FACTS = {
    "r_version": {"value": "4.6.2", "source": "tools/r_fixtures.sh"},
    "consent_wording": {"value": None, "source": "the owner"},
}
PEOPLE = pd.DataFrame(
    {
        "pid": [f"S{i:03d}" for i in range(1, 13)],
        "wave": [1] * 6 + [2] * 6,
        "gender": ["F"] * 8 + ["M"] * 4,
        "has_messages": [True] * 12,
        "has_survey": [True] * 11 + [False],
    }
)


def sources(source: str = "synthetic", **runs: Run | None) -> CardSources:
    every = {
        "replication_2026": Run("replication_2026", RECORD, {"model.aic": 246.2272}),
        "replication_2019": None,
        "cv_lightgbm_all": None,
        **runs,
    }
    unavailable = frozenset({"replication_2019"})
    return CardSources(source, every, FACTS, PEOPLE, default_catalogue(), unavailable)


def text(card: CardSources, placeholder: str) -> tuple[str, str]:
    resolved = card.resolve(placeholders(placeholder)[0])
    return resolved.text, resolved.note


def test_thesis_constants_walk_keys_with_dots() -> None:
    card = sources()
    assert text(card, "{{thesis:CONFUSION.0.42.tp}}")[0] == "6"
    assert text(card, "{{thesis:COEFFICIENTS.msg_freq_ore.04.1|f1}}")[0] == "481.7"
    assert text(card, "{{thesis:HAND.s1_1.n_f.0|int}}")[0] == "261"
    with pytest.raises(CardError, match="no thesis constant"):
        text(card, "{{thesis:CONFUSION.0.43.tp}}")


def test_code_constants_come_from_fbgc_packages_only() -> None:
    card = sources()
    value, note = text(card, "{{code:fbgc_pipeline.anonymize.k_anonymity.K_MIN}}")
    assert (value, note) == ("5", "constant `K_MIN` in fbgc_pipeline/anonymize/k_anonymity.py")
    with pytest.raises(CardError, match="fbgc packages only"):
        text(card, "{{code:os.sep}}")
    for private in ("fbgc_ml.cards.constants.__file__", "fbgc_ml.cards.constants._x"):
        with pytest.raises(CardError, match="public upper-case"):
            text(card, "{{code:" + private + "}}")


def test_facts_and_missing_facts() -> None:
    card = sources()
    assert text(card, "{{fact:r_version}}") == (
        "4.6.2",
        "facts.yaml `r_version`: tools/r_fixtures.sh",
    )
    assert text(card, "{{fact:consent_wording}}")[0] == NOT_SUPPLIED
    with pytest.raises(CardError, match="no entry 'nothing'"):
        text(card, "{{fact:nothing}}")


def test_run_metrics_name_the_run() -> None:
    value, note = text(sources(), "{{metric:replication_2026:model.aic|f2}}")
    assert value == "246.23"
    assert note == "run `2026-replication-synthetic-0a1b2c3d`, metric `model.aic`"
    with pytest.raises(CardError, match="has no metric 'model.bic'"):
        text(sources(), "{{metric:replication_2026:model.bic}}")


def test_absent_runs() -> None:
    assert text(sources(), "{{metric:replication_2019:model.aic}}")[0] == SYNTHETIC_NA
    with pytest.raises(CardError, match="names no replication_2019 run for the private"):
        text(sources("private"), "{{metric:replication_2019:model.aic}}")
    with pytest.raises(CardError, match="no alias 'replication_2018'"):
        text(sources(), "{{metric:replication_2018:model.aic}}")


def test_2026_rows_go_through_the_mapping_and_wait_for_2b() -> None:
    assert text(sources(), "{{m2026:cv_lightgbm_all:roc_auc}}")[0] == PENDING_2B
    name = metric_name("cv_lightgbm_all", "roc_auc")
    run = Run(
        "cv_lightgbm_all",
        {**RECORD, "run_id": "2026-nested_cv-synthetic-0a1b2c3d"},
        {name: 0.71234},
    )
    assert text(sources(cv_lightgbm_all=run), "{{m2026:cv_lightgbm_all:roc_auc|f3}}")[0] == "0.712"


def test_a_private_render_never_prints_pending_2b() -> None:
    private = sources("private")
    with pytest.raises(CardError, match="no results folder for cv_lightgbm_all"):
        text(private, "{{m2026:cv_lightgbm_all:roc_auc}}")
    with pytest.raises(CardError, match="no results folder for cv_lightgbm_all"):
        text(private, "{{metric:cv_lightgbm_all:roc_auc.mean}}")
    run = Run("cv_lightgbm_all", {**RECORD, "run_id": "2026-nested_cv-private-0a1b2c3d"}, {})
    with pytest.raises(CardError, match="has no metric"):
        text(sources("private", cv_lightgbm_all=run), "{{m2026:cv_lightgbm_all:roc_auc}}")


def test_catalogue_and_people_counts() -> None:
    card = sources()
    assert text(card, "{{catalogue:total}}")[0] == str(len(default_catalogue().features))
    assert text(card, "{{catalogue:family.dictionary}}")[0] == "440"
    assert text(card, "{{people:gender.F}}") == ("8", "data/synthetic/participants.csv: gender = F")
    assert text(card, "{{people:has_survey}}")[0] == "11"
    with pytest.raises(CardError, match="below 5"):
        text(card, "{{people:gender.M}}")


def test_derived_numbers() -> None:
    card = sources()
    assert text(card, "{{calc:accuracy_042|pct1}}")[0] == "80.6%"
    assert text(card, "{{calc:always_f_accuracy|pct1}}")[0] == "79.0%"
    assert text(card, "{{calc:one_man_sensitivity|pct1}}")[0] == "7.7%"
    assert text(card, "{{calc:sample|int}}")[0] == "324"


def test_an_unknown_source_is_an_error() -> None:
    with pytest.raises(CardError, match="unknown placeholder source 'web'"):
        text(sources(), "{{web:anything}}")
