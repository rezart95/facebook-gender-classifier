"""A fact the owner has not supplied (`value: null`): a placeholder in the synthetic render only."""

from pathlib import Path

import pandas as pd
import pytest

from fbgc_core.catalogue import default_catalogue
from fbgc_ml.cards.build import render_cards
from fbgc_ml.cards.facts import NOT_SUPPLIED
from fbgc_ml.cards.placeholders import CardError, placeholders
from fbgc_ml.cards.resolver import CardSources, load_facts
from fbgc_ml.cards.runs import load_runs
from fbgc_ml.data.analysis import load_synthetic

REPO = Path(__file__).resolve().parents[2]
FACTS = {"launch_gate": {"value": None, "source": "the repository owner"}}
GATE = "{{fact:launch_gate}}"


def card(source: str, facts: dict[str, dict]) -> CardSources:
    people = pd.DataFrame(columns=["pid", "wave", "gender", "has_messages", "has_survey"])
    return CardSources(source, {}, facts, people, default_catalogue())


def test_a_null_fact_is_a_placeholder_in_the_synthetic_render() -> None:
    resolved = card("synthetic", FACTS).resolve(placeholders(GATE)[0])
    assert resolved.text == NOT_SUPPLIED
    assert resolved.note == "facts.yaml `launch_gate`: not supplied yet (the repository owner)"


def test_a_null_fact_stops_the_private_render_naming_the_fact() -> None:
    with pytest.raises(CardError, match="facts.yaml `launch_gate`.*private"):
        card("private", FACTS).resolve(placeholders(GATE)[0])


@pytest.mark.parametrize("source", ["synthetic", "private"])
def test_the_note_of_a_null_fact_is_screened_first_in_both_renders(source: str) -> None:
    facts = {"launch_gate": {"value": None, "source": "ask " + "x" + "@" + "example"}}
    with pytest.raises(CardError, match="`launch_gate` source holds an @"):
        card(source, facts).resolve(placeholders(GATE)[0])


def test_a_private_data_card_with_a_committed_null_fact_is_refused() -> None:
    """The committed facts.yaml still has null entries: the private render must not print them."""
    data = load_synthetic(REPO / "data" / "synthetic")
    runs = load_runs("synthetic", REPO / "data" / "results")
    runs["replication_2019"] = runs["replication_2026"]
    runs["stability_2019"] = runs["stability_2026"]
    facts = load_facts()
    nulls = sorted(key for key, entry in facts.items() if entry["value"] is None)
    if not nulls:
        pytest.skip("every fact is supplied")
    sources = CardSources("private", runs, facts, data.participants, data.catalogue)
    with pytest.raises(CardError, match="facts.yaml `(" + "|".join(nulls) + ")`"):
        render_cards(sources)
