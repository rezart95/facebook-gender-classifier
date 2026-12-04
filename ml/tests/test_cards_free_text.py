"""Free text in facts.yaml (string values and source notes) is screened when a card renders.

The facts are the one path by which owner-typed text reaches a private card, so a value or a
note holding an email, a long number, a URL, a phone number or something shaped like a name is
refused. Every string below is invented.
"""

import pandas as pd
import pytest

from fbgc_core.catalogue import default_catalogue
from fbgc_ml.cards.facts import ALLOWED_PHRASES, resolve_fact, screen_free_text
from fbgc_ml.cards.placeholders import CardError, placeholders
from fbgc_ml.cards.resolver import CardSources, load_facts

REFUSED = {
    "an @": "write to someone" + "@" + "example",
    "a run of 4+ digits": "protocol " + "48" + "213",
    "a year glued to a number": "approval " + "2019" + "/" + "77",
    "a URL with a scheme": "see " + "https" + "://example",
    "a www address": "see " + "www" + ".example",
    "a domain": "the form on " + "ethics.example" + ".it",
    "a phone number": "call " + "+39 " + "049 82" + " 76 54",
    "two capitalised words": "approved by " + "Mara" + " Ventura",
    "an initial and a surname": "signed by " + "M." + " Ventura",
    "a title and a surname": "signed by " + "Prof." + " Ventura",
    "an et al. citation": "after " + "Ventura" + " et al.",
    "a phone number ending in a year": "call " + "049 827 " + "2019",
    "a protocol number after a year": "Prot. n. " + "2019 " + "123",
    "a surname, a name": "signed " + "Ventura," + " Mara",
    "a name in capitals": "signed " + "Mara" + " VENTURA",
    "a surname and an initial": "signed " + "Ventura" + " M.",
    "a lowercase title": "signed " + "dott." + " Ventura",
}


@pytest.mark.parametrize("what", sorted(REFUSED))
def test_name_like_or_contact_text_is_refused(what: str) -> None:
    with pytest.raises(CardError, match="facts.yaml `x`"):
        screen_free_text(REFUSED[what], "facts.yaml `x`")


def test_plain_text_years_and_reviewed_phrases_pass() -> None:
    for text in (
        "the pinned rocker/r-ver image in tools/r_fixtures.sh",
        "docs/extraction-golden-report.md (options faithful_12m_correct, the best match)",
        "the 2019 theses, which describe a six-month observation window",
        "R 4.6.2 and the DPSS consent form",
        *ALLOWED_PHRASES,
    ):
        screen_free_text(text, "facts.yaml `x`")


def test_a_long_numeric_fact_is_refused() -> None:
    facts = {"x": {"value": 3401234567, "source": "a form"}}
    with pytest.raises(CardError, match="facts.yaml `x`"):
        resolve_fact(facts, "x", None, "synthetic")


def test_every_committed_fact_passes_the_screen() -> None:
    for key, entry in load_facts().items():
        screen_free_text(entry["source"], f"facts.yaml `{key}` source")
        if isinstance(entry["value"], str):
            screen_free_text(entry["value"], f"facts.yaml `{key}`")


def card(facts: dict[str, dict], source: str = "private") -> CardSources:
    people = pd.DataFrame(columns=["pid", "wave", "gender", "has_messages", "has_survey"])
    return CardSources(source, {}, facts, people, default_catalogue())


@pytest.mark.parametrize("field", ["value", "source"])
@pytest.mark.parametrize("source", ["synthetic", "private"])
def test_the_resolver_screens_value_and_note_at_render_time(field: str, source: str) -> None:
    entry = {"value": "the signed consent form", "source": "the repository owner"}
    entry[field] = "approved by " + "Mara" + " Ventura"
    with pytest.raises(CardError, match="consent_wording"):
        card({"consent_wording": entry}, source).resolve(
            placeholders("{{fact:consent_wording}}")[0]
        )


def test_a_note_of_an_unsupplied_fact_is_screened_too() -> None:
    entry = {"value": None, "source": "ask " + "x" + "@" + "example"}
    with pytest.raises(CardError, match="launch_gate"):
        card({"launch_gate": entry}).resolve(placeholders("{{fact:launch_gate}}")[0])
