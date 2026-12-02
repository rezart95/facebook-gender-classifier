"""Card placeholders: parsing, number formats and the check on stray digits in templates."""

import pytest

from fbgc_ml.cards.placeholders import (
    CardError,
    Placeholder,
    format_value,
    placeholders,
    stray_digits,
)


def test_placeholders_are_parsed_in_order() -> None:
    text = "AIC {{thesis:FINAL_AIC|f2}} vs {{metric:replication_2026:model.aic}}."
    assert placeholders(text) == [
        Placeholder("{{thesis:FINAL_AIC|f2}}", "thesis", "FINAL_AIC", "f2"),
        Placeholder(
            "{{metric:replication_2026:model.aic}}", "metric", "replication_2026:model.aic", None
        ),
    ]


def test_an_unknown_format_is_refused() -> None:
    with pytest.raises(CardError, match="unknown format 'x9'"):
        placeholders("{{thesis:NULL_AIC|x9}}")


@pytest.mark.parametrize(
    ("value", "fmt", "text"),
    [
        (62.0, None, "62"),
        (0.80645, None, "0.8065"),
        (248.2455, "f2", "248.25"),
        (0.806451, "pct1", "80.6%"),
        (13.0, "int", "13"),
        (-1633.5915, "f1", "-1633.6"),
        ("4.6.2", None, "4.6.2"),
    ],
)
def test_formats(value: float | str, fmt: str | None, text: str) -> None:
    assert format_value(value, fmt) == text


def test_int_refuses_a_fraction() -> None:
    with pytest.raises(CardError, match="not a whole number"):
        format_value(0.5, "int")


def test_numbers_outside_placeholders_are_found() -> None:
    template = "# Card\n\nThe model scored 80.6% on {{calc:scored_042}} people.\n"
    assert stray_digits(template) == [
        "line 3: The model scored 80.6% on {{calc:scored_042}} people."
    ]


def test_the_line_number_counts_every_line() -> None:
    template = "a\n\n`code` {{calc:x}}\nfine\nbad 7 here {{calc:y|f1}}\n"
    assert stray_digits(template) == ["line 5: bad 7 here {{calc:y|f1}}"]


def test_a_placeholder_cannot_span_lines() -> None:
    assert placeholders("{{thesis:NULL\nAIC}}") == []
    with pytest.raises(CardError, match="malformed placeholder"):
        stray_digits("value {{thesis:NULL\nAIC}}")


def test_a_malformed_placeholder_is_an_error() -> None:
    with pytest.raises(CardError, match="malformed placeholder"):
        stray_digits("value {{thesis:NULL_AIC")


@pytest.mark.parametrize(
    ("value", "fmt"),
    [
        (float("nan"), None),
        (float("inf"), "f2"),
        (float("-inf"), "pct1"),
        (True, None),
        (False, "int"),
        ("4.6.2", "f2"),
        ("text", "int"),
    ],
)
def test_format_refuses_what_is_no_number(value: float | str, fmt: str | None) -> None:
    with pytest.raises(CardError):
        format_value(value, fmt)
