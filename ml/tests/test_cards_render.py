"""Rendering: values with footnotes, the banner, the sources section, refusals, determinism."""

import re
from pathlib import Path

import pytest

from fbgc_ml.cards import safety
from fbgc_ml.cards.placeholders import CardError, Placeholder
from fbgc_ml.cards.render import SYNTHETIC_BANNER, Resolved, RunUsed, render

VALUES = {
    "fact:alpha": Resolved("12", "facts.yaml `alpha`: a source"),
    "fact:beta": Resolved("0.42", "thesis constant `TUNED_THRESHOLD`"),
    "fact:again": Resolved("12", "facts.yaml `alpha`: a source"),
}
RUN = RunUsed(
    "replication_2026", "2026-replication-synthetic-af70be22", "7eb5a73de18f" * 5, "a1f4fb7" * 6
)


def resolve(placeholder: Placeholder) -> Resolved:
    return VALUES[f"{placeholder.source}:{placeholder.argument}"]


def test_values_get_footnotes_shared_by_equal_sources() -> None:
    text = render("A {{fact:alpha}}, B {{fact:beta}}, C {{fact:again}}.\n", resolve)
    assert text.startswith("A 12[^1], B 0.42[^2], C 12[^1].\n\n## Sources\n")
    assert "[^1]: facts.yaml `alpha`: a source\n[^2]: thesis constant `TUNED_THRESHOLD`" in text


def test_the_banner_and_the_runs_used() -> None:
    text = render("A {{fact:alpha}}.\n", resolve, [RUN], SYNTHETIC_BANNER)
    assert text.startswith(SYNTHETIC_BANNER + "\n\nA 12[^1].")
    assert "| replication_2026 | `2026-replication-synthetic-af70be22` | `7eb5a73de18f` |" in text
    assert text.endswith("`a1f4fb7` |\n")


def test_rendering_is_deterministic() -> None:
    template = "A {{fact:beta}} and {{fact:alpha}}.\n"
    assert render(template, resolve, [RUN]) == render(template, resolve, [RUN])


def test_stray_numbers_are_refused() -> None:
    with pytest.raises(CardError, match="numbers outside placeholders: line 1"):
        render("Accuracy 80.6% here.\n", resolve)


def test_an_unknown_value_stops_the_render() -> None:
    with pytest.raises(CardError, match=r"\{\{fact:gamma\}\}"):
        render("A {{fact:gamma}}.\n", resolve)


def test_a_pid_or_a_code_in_the_output_is_refused() -> None:
    pid = "P" + "123"
    code = "AB" + "1234"
    leaky = {"fact:alpha": Resolved(pid, "x"), "fact:beta": Resolved(code, "y")}
    with pytest.raises(CardError, match="participant id"):
        render("A {{fact:alpha}}.\n", lambda p: leaky[f"{p.source}:{p.argument}"])
    with pytest.raises(CardError, match="code-shaped"):
        render("B {{fact:beta}}.\n", lambda p: leaky[f"{p.source}:{p.argument}"])


def test_small_cells_are_refused() -> None:
    assert safety.check_cell(5, "gender = M") == 5
    with pytest.raises(CardError, match="below 5"):
        safety.check_cell(4, "gender = M")


def test_the_patterns_are_the_leak_guards() -> None:
    from leak_guard_scan import CODE_PATTERN, PID_PATTERN

    assert safety.CODE_PATTERN.pattern == CODE_PATTERN.pattern
    assert safety.PID_PATTERN.pattern == PID_PATTERN.pattern


def test_templates_hold_no_code_shaped_text() -> None:
    folder = Path(safety.__file__).parent / "templates"
    for path in folder.glob("*.md"):
        text = path.read_text(encoding="utf-8")
        assert not safety.CODE_PATTERN.search(text), path.name
        assert not re.search(safety.PID_PATTERN, text), path.name
