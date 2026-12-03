"""Participant counts carry `count=` so the renderer refuses one below the smallest cell."""

import pandas as pd
import pytest

from fbgc_core.catalogue import default_catalogue
from fbgc_ml.cards.placeholders import CardError, placeholders
from fbgc_ml.cards.render import render
from fbgc_ml.cards.resolver import CardSources
from fbgc_ml.cards.runs import Run
from fbgc_ml.cards.sources_2026 import is_participant_count

RECORD = {"run_id": "2026-replication-synthetic-0a1b2c3d", "fingerprint": "f", "git_commit": "c"}
PEOPLE = pd.DataFrame(
    {
        "wave": [1] * 8 + [2] * 8,
        "gender": ["F"] * 8 + ["M"] * 3 + ["other"] * 5,  # F: 8 of 16, so 8 are left out
        "has_messages": [True] * 16,
        "has_survey": [True] * 16,
    }
)
METRICS = {"test.n_m": 19.0, "test.n_f_scored": 3.0, "test.tp_at_0.42": 2.0, "model.aic": 246.2}


def card() -> CardSources:
    runs = {"replication_2026": Run("replication_2026", RECORD, METRICS)}
    return CardSources("synthetic", runs, {}, PEOPLE, default_catalogue())


def resolve(placeholder: str):
    return card().resolve(placeholders(placeholder)[0])


def test_people_and_size_metrics_carry_their_count() -> None:
    assert resolve("{{people:gender.F}}").count == 8
    assert resolve("{{metric:replication_2026:test.n_m}}").count == 19
    assert resolve("{{metric:replication_2026:model.aic}}").count is None
    assert resolve("{{thesis:CONFUSION.0.42.tp}}").count is None


def test_a_size_below_the_threshold_stops_the_render() -> None:
    assert "8[^1]" in render("F: {{people:gender.F}}", card().resolve)
    for template in (
        "M: {{people:gender.M}}",
        "F: {{metric:replication_2026:test.n_f_scored}}",
        "TP: {{metric:replication_2026:test.tp_at_0.42}}",  # a confusion cell is a cross-tab cell
    ):
        with pytest.raises(CardError, match="below 5"):
            render(template, card().resolve)


def test_which_metrics_count_participants() -> None:
    sizes = ["s1_1.n_m", "data.train_rows", "model.n_used", "population.n", "test.n_m_scored"]
    cells = ["test.tp_at_0.42", "test.fn_at_0.5", "nine_term.tn_at_0.42"]
    assert all(is_participant_count(name) for name in sizes + cells)
    others = ["model.aic", "cv.n_folds", "test.accuracy_at_0.42", "test.tuned_2019_has_042"]
    assert not any(is_participant_count(n) for n in others)


def test_a_text_value_refuses_a_number_format() -> None:
    facts = {"r_version": {"value": "4.6.2", "source": "x"}}
    sources = CardSources("synthetic", {}, facts, PEOPLE, default_catalogue())
    with pytest.raises(CardError, match="cannot take the number format"):
        sources.resolve(placeholders("{{fact:r_version|f1}}")[0])
