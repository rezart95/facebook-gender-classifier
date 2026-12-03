"""`{{agree:...}}`: yes when a run value rounds to the thesis value, no when it does not."""

from pathlib import Path

import pandas as pd
import pytest

from fbgc_core.catalogue import default_catalogue
from fbgc_ml.cards.agree import reproduced
from fbgc_ml.cards.build import render_cards
from fbgc_ml.cards.placeholders import CardError, placeholders
from fbgc_ml.cards.resolver import CardSources, load_facts
from fbgc_ml.cards.runs import Run, load_runs
from fbgc_ml.data.analysis import load_synthetic
from fbgc_ml.replication.thesis import NULL_AIC

REPO = Path(__file__).resolve().parents[2]
RECORD = {"run_id": "2026-replication-synthetic-0a1b2c3d", "fingerprint": "f", "git_commit": "c"}
PEOPLE = pd.DataFrame({"wave": [1], "gender": ["F"], "has_messages": [True], "has_survey": [True]})
AGREE = "{{agree:replication_2026:step_null.start_aic:thesis:NULL_AIC:4}}"


def verdict(value: float, source: str = "synthetic") -> str:
    metrics = {"step_null.start_aic": value}
    runs = {"replication_2026": Run("replication_2026", RECORD, metrics)}
    card = CardSources(source, runs, {}, PEOPLE, default_catalogue())
    return card.resolve(placeholders(AGREE)[0]).text


def test_the_thesis_value_is_reproduced() -> None:
    assert reproduced(NULL_AIC, "thesis", "NULL_AIC", 4)[0] == "yes"
    assert verdict(NULL_AIC) == "yes"
    assert verdict(NULL_AIC + 0.00004) == "yes"  # within half a unit of the last place


def test_a_value_off_in_the_last_compared_decimal_is_not() -> None:
    assert reproduced(NULL_AIC + 0.0001, "thesis", "NULL_AIC", 4)[0] == "no"
    assert verdict(NULL_AIC - 0.0001) == "no"
    assert reproduced(NULL_AIC + 0.0001, "thesis", "NULL_AIC", 3)[0] == "yes"  # coarser compare


def test_an_unknown_kind_or_name_is_a_card_error() -> None:
    with pytest.raises(CardError, match="thesis or calc"):
        reproduced(1.0, "fact", "NULL_AIC", 4)
    with pytest.raises(CardError, match="no thesis constant"):
        reproduced(1.0, "thesis", "NOT_A_CONSTANT", 4)
    with pytest.raises(CardError, match="no calculation"):
        reproduced(1.0, "calc", "not_a_calculation", 4)
    metrics = {"step_null.start_aic": 1.0}
    runs = {"replication_2026": Run("replication_2026", RECORD, metrics)}
    card = CardSources("synthetic", runs, {}, PEOPLE, default_catalogue())
    with pytest.raises(CardError, match="no calculation"):
        card.resolve(placeholders("{{agree:replication_2026:step_null.start_aic:calc:nope:4}}")[0])
    with pytest.raises(CardError, match="agree needs"):
        card.resolve(placeholders("{{agree:replication_2026:step_null.start_aic:thesis:x}}")[0])


def test_a_private_render_with_a_missing_run_is_a_card_error() -> None:
    synthetic = load_runs("synthetic", REPO / "data" / "results")
    runs = {
        alias: (None if alias == "replication_2026" else run) for alias, run in synthetic.items()
    }
    data = load_synthetic(REPO / "data" / "synthetic")
    card = CardSources("private", runs, load_facts(), data.participants, data.catalogue)
    with pytest.raises(CardError, match="no results folder for replication_2026"):
        card.resolve(placeholders(AGREE)[0])
    with pytest.raises(CardError):
        render_cards(card)
