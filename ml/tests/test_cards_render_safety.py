"""Rendering fails closed: resolver faults, one-pass substitution, small counts, leaks, order."""

import random

import pytest

from fbgc_ml.cards.placeholders import CardError, Placeholder
from fbgc_ml.cards.render import Resolved, RunUsed, render

PID = "P" + "123"
CODE = "AB" + "1234"


def only(resolved: Resolved):
    return lambda placeholder: resolved


def test_a_lookup_error_names_the_placeholder() -> None:
    def broken(placeholder: Placeholder) -> Resolved:
        raise LookupError("nothing there")

    with pytest.raises(CardError, match=r"\{\{fact:alpha\}\}"):
        render("A {{fact:alpha}}.\n", broken)


@pytest.mark.parametrize("text", ["", " ", "\n\t"])
def test_an_empty_value_is_refused(text: str) -> None:
    with pytest.raises(CardError, match=r"empty value.*\{\{fact:alpha\}\}"):
        render("A {{fact:alpha}}.\n", only(Resolved(text, "a note")))


@pytest.mark.parametrize("note", ["", " ", "\n"])
def test_an_empty_note_is_refused(note: str) -> None:
    with pytest.raises(CardError, match=r"empty source note.*\{\{fact:alpha\}\}"):
        render("A {{fact:alpha}}.\n", only(Resolved("12", note)))


def test_a_value_holding_a_placeholder_is_refused_not_substituted() -> None:
    values = {"alpha": Resolved("see {{fact:beta}}", "note a"), "beta": Resolved("7", "note b")}
    with pytest.raises(CardError, match="left in the rendered card"):
        render("A {{fact:alpha}} B {{fact:beta}}.\n", lambda p: values[p.argument])


def test_footnotes_follow_the_template_not_the_values() -> None:
    values = {"alpha": Resolved("[^2]", "note a"), "beta": Resolved("7", "note b")}
    text = render("A {{fact:alpha}} B {{fact:beta}}.\n", lambda p: values[p.argument])
    assert text.startswith("A [^2][^1] B 7[^2].\n")
    assert "[^1]: note a\n[^2]: note b" in text


def test_a_small_count_stops_the_render() -> None:
    with pytest.raises(CardError, match=r"\{\{fact:alpha\}\}.*below 5"):
        render("A {{fact:alpha}}.\n", only(Resolved("4", "a note", count=4)))
    assert render("A {{fact:alpha}}.\n", only(Resolved("5", "a note", count=5))).startswith("A 5")


def test_a_malformed_placeholder_stops_the_render() -> None:
    with pytest.raises(CardError, match="malformed placeholder"):
        render("A {{fact:alpha and more.\n", only(Resolved("1", "n")))


def test_an_unknown_format_stops_the_render() -> None:
    with pytest.raises(CardError, match="unknown format 'x9'"):
        render("A {{fact:alpha|x9}}.\n", only(Resolved("1", "n")))


def test_a_pid_in_static_text_a_note_or_the_runs_table_is_refused() -> None:
    fine = Resolved("12", "a note")
    with pytest.raises(CardError, match="participant id"):
        render(f"Spoken by `{PID}` here.\n", only(fine))
    with pytest.raises(CardError, match="participant id"):
        render("A {{fact:alpha}}.\n", only(Resolved("12", f"from {PID}")))
    run = RunUsed("replication_2026", PID, "7eb5a73de18f", "a1f4fb7")
    with pytest.raises(CardError, match="participant id"):
        render("A {{fact:alpha}}.\n", only(fine), [run])


def test_a_code_in_static_text_a_note_or_the_runs_table_is_refused() -> None:
    fine = Resolved("12", "a note")
    with pytest.raises(CardError, match="code-shaped"):
        render(f"Spoken by `{CODE}` here.\n", only(fine))
    with pytest.raises(CardError, match="code-shaped"):
        render("A {{fact:alpha}}.\n", only(Resolved("12", f"from {CODE}")))
    run = RunUsed("replication_2026", CODE, "7eb5a73de18f", "a1f4fb7")
    with pytest.raises(CardError, match="code-shaped"):
        render("A {{fact:alpha}}.\n", only(fine), [run])


def test_the_order_of_the_runs_does_not_matter() -> None:
    runs = [RunUsed(f"alias_{n % 3}", f"run-{n}", "f" * 40, "c" * 40) for n in range(9)]
    reference = render("A {{fact:alpha}}.\n", only(Resolved("12", "n")), runs)
    for seed in range(5):
        shuffled = random.Random(seed).sample(runs, len(runs))
        assert render("A {{fact:alpha}}.\n", only(Resolved("12", "n")), shuffled) == reference
