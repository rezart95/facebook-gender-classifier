"""A count shown against a total is refused when the people left over are fewer than 5.

Subtraction would otherwise give the small group away (spec 2c section 7, marginal differencing).
Thesis constants are public and carry no count, so they are exempt from the below-5 rule.
"""

import pandas as pd
import pytest

from fbgc_core.catalogue import default_catalogue
from fbgc_ml.cards.placeholders import CardError, placeholders
from fbgc_ml.cards.render import Resolved, render
from fbgc_ml.cards.resolver import CardSources
from fbgc_ml.cards.runs import Run

RECORD = {"run_id": "2026-replication-synthetic-0a1b2c3d", "fingerprint": "f", "git_commit": "c"}
PEOPLE = pd.DataFrame(
    {
        "wave": [1] * 12 + [2] * 8,
        "gender": ["F"] * 14 + ["M"] * 6,
        "has_messages": [True] * 17 + [False] * 3,  # 17 of 20: the complement is 3
        "has_survey": [True] * 12 + [False] * 8,
    }
)
METRICS = {"test.n_scored": 65.0, "test.n_m_scored": 62.0, "population.n": 40.0}


def card() -> CardSources:
    runs = {"replication_2026": Run("replication_2026", RECORD, METRICS)}
    return CardSources("synthetic", runs, {}, PEOPLE, default_catalogue())


def resolve(placeholder: str) -> Resolved:
    return card().resolve(placeholders(placeholder)[0])


def test_a_people_count_carries_the_complement() -> None:
    assert resolve("{{people:has_survey}}").complement == 8
    assert resolve("{{people:gender.F}}").complement == 6
    assert resolve("{{people:total}}").complement is None


def test_a_count_whose_complement_is_below_5_is_refused() -> None:
    assert resolve("{{people:has_messages}}").count == 17  # large enough alone
    with pytest.raises(CardError, match="below 5"):
        render("With: {{people:has_messages}}", card().resolve)
    assert "12[^1]" in render("Survey: {{people:has_survey}}", card().resolve)


def test_a_run_group_size_is_refused_by_its_complement_too() -> None:
    # 62 of 65 scored: the 3 others would be shown by subtraction
    with pytest.raises(CardError, match="below 5"):
        render("M: {{metric:replication_2026:test.n_m_scored}}", card().resolve)


def test_thesis_constants_are_exempt_from_the_below_5_rule() -> None:
    # a thesis cell of 3 (the tuned model's true M count at 0.5) is public and carries no count
    resolved = resolve("{{thesis:CONFUSION.0.5.tp}}")
    assert resolved.text == "3" and resolved.count is None and resolved.complement is None
    assert render("tp {{thesis:CONFUSION.0.5.tp}}", card().resolve).startswith("tp 3[^1]")
