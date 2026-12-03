"""The check on stray digits: the forms the templates use pass, every known bypass is caught."""

import pytest

from fbgc_ml.cards.placeholders import MILESTONES, SECTIONS, YEARS, stray_digits

FORMS = [
    'This card follows Mitchell et al. (2019), "Model Cards for Model Reporting".',
    "- **2019:** a logistic regression; **2026:** the remake.",
    "People with a label in the 2015-2017 exports, downloaded between 2015 and 2017.",
    "The label is a field from 2015: a binary choice.",
    "Collected in 2019.",
    "It was written in 2026.\nAnd read in 2019.",
    "Test table of the thesis (§3.4); a person is called M.",
    "Nested cross-validation (2b), and 2b again.",
    "The column `msg_freq_ore.04` and `k = 2` and [a link](docs/v2/file.md) carry digits.",
    "The [catalogue](../catalogue/features.yaml) lists {{catalogue:total}} features.",
    "Value {{thesis:CONFUSION.0.42.tp|int}} and {{calc:x}}.",
]


@pytest.mark.parametrize("text", FORMS)
def test_the_forms_the_templates_use_pass(text: str) -> None:
    assert stray_digits(text + "\n") == []


@pytest.mark.parametrize(
    "text",
    [
        "A number `80.6%` in a code span.",
        "A number `62` in a code span.",
        "A number `1,200 - 3.5` in a code span.",
        "We kept 1950 messages.",
        "Accuracy 2019% .",
        "Accuracy 2019 % here.",
        "Accuracy 2019.5 here.",
        "A value of 0.2019 here.",
        "The year 2020 is not named by any template.",
        "Part 7 of the people.",
        "see §99.99 people",
        "see §3.45 people",
        "62. people were kept",
        "1. people were kept",
        "Only 4a things were kept.",
        "A link [x](80.6) with a number.",
        "A split `80.6\n%` span.",
    ],
)
def test_the_known_bypasses_are_caught(text: str) -> None:
    assert stray_digits(text + "\n") != []


def test_the_allowlists_are_the_template_forms() -> None:
    assert YEARS == (2015, 2017, 2019, 2026)
    assert MILESTONES == ("2b",)
    assert SECTIONS == ("3.4",)


def test_a_rejected_code_span_does_not_swallow_the_next_one() -> None:
    found = stray_digits("`80.6%` and `col.04` here\n")
    assert found == ["line 1: `80.6%` and `col.04` here"]
