"""`for_source`: synthetic-only blocks are kept or dropped, and every malformed one fails closed."""

import pytest

from fbgc_ml.cards.guards_2026 import for_source
from fbgc_ml.cards.placeholders import CardError

OPEN, CLOSE = "<!-- synthetic-only -->\n", "<!-- /synthetic-only -->\n"
GOOD = "Before.\n\n" + OPEN + "Light profile only.\n" + CLOSE + "\nAfter.\n"


def test_a_closed_block_is_kept_in_the_synthetic_render_and_dropped_in_the_private_one() -> None:
    assert for_source(GOOD, "synthetic") == "Before.\n\nLight profile only.\n\nAfter.\n"
    assert for_source(GOOD, "private") == "Before.\n\nAfter.\n"


@pytest.mark.parametrize("source", ["synthetic", "private", "other"])
def test_an_unclosed_marker_raises(source: str) -> None:
    with pytest.raises(CardError, match="not closed"):
        for_source("Before.\n\n" + OPEN + "Light profile only.\n\nAfter.\n", source)


@pytest.mark.parametrize("source", ["synthetic", "private", "other"])
def test_a_stray_closing_marker_raises(source: str) -> None:
    with pytest.raises(CardError, match="synthetic-only"):
        for_source("Before.\n\n" + CLOSE + "\nAfter.\n", source)


NESTED = (
    OPEN + "Outer.\n" + OPEN + "Inner.\n" + CLOSE + "Outer again.\n" + CLOSE,
    OPEN + "Outer.\n" + OPEN + "Inner.\n" + CLOSE,  # two openers share one closer
)


@pytest.mark.parametrize("source", ["synthetic", "private", "other"])
@pytest.mark.parametrize("text", NESTED)
def test_a_nested_marker_raises(text: str, source: str) -> None:
    with pytest.raises(CardError, match="synthetic-only"):
        for_source("Before.\n\n" + text + "\nAfter.\n", source)


def test_an_unknown_source_drops_the_block_and_leaves_no_marker_text() -> None:
    kept = for_source(GOOD, "other")
    assert kept == "Before.\n\nAfter.\n"
    assert "synthetic-only" not in kept and "<!--" not in kept and "Light profile" not in kept


@pytest.mark.parametrize("source", ["synthetic", "private", "other"])
@pytest.mark.parametrize(
    "text",
    [
        "A.\n\n<!-- Synthetic-Only -->\nHidden.\n<!-- /Synthetic-Only -->\n\nB.\n",
        "A.\n\n<!-- a note the reader would not see -->\n\nB.\n",
    ],
)
def test_any_other_html_comment_is_refused(text: str, source: str) -> None:
    with pytest.raises(CardError, match="comment"):
        for_source(text, source)
