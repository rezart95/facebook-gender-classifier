"""Facts (facts.yaml): hand-entered values with their sources, screened as free text.

The facts are the one path by which owner-typed text reaches a card, so every string value and
every `source:` note is screened when a card renders, in both renders. Refused: an `@`, a URL,
a phone-like number, any run of four or more digits (one of the reviewed YEARS standing alone
excepted), and anything shaped like a name: two capitalised words in a row (a title or an
initial counts as a word), or a capitalised word before "et al.". A phrase a card legitimately
needs is added to ALLOWED_PHRASES, on purpose and after review; nothing else is exempt.
"""

from __future__ import annotations

import re

from fbgc_ml.cards.placeholders import YEARS, CardError, format_value
from fbgc_ml.cards.render import Resolved

NOT_SUPPLIED = "to be supplied by the owner"
# Reviewed phrases the cards cite (the model card's reference); a fact may quote them.
ALLOWED_PHRASES = ("Mitchell et al.", "Model Cards for Model Reporting")

_YEAR = re.compile(rf"(?<![\d./-])(?:{'|'.join(map(str, YEARS))})(?![\d%]|[./-]\d)")
_UP, _LOW = "A-ZÀ-ÖØ-Þ", "a-zß-öø-ÿ'’-"
_C = rf"[{_UP}][{_LOW}]+"  # a capitalised word: Mara, O'Neil
_NAME = rf"\b{_C}\s+{_C}|\b(?:{_C}|[{_UP}])\.\s*{_C}|\b{_C}\s+et al\."  # +Prof., M. Ventura
SCREENS = (
    ("an @", re.compile(r"@")),
    ("a URL", re.compile(r"https?://|www\.|\b[\w-]+\.(?:com|org|net|edu|gov|it|eu|io|info)\b")),
    ("a phone-like number", re.compile(r"\d(?:[\s().+-]*\d){6,}")),
    ("a run of four or more digits", re.compile(r"\d{4,}")),
    ("something shaped like a name", re.compile(_NAME)),
)


def screen_free_text(text: str, what: str) -> str:
    """Return `text` unchanged, or refuse it naming `what` (never echoing the text itself)."""
    rest = text
    for phrase in ALLOWED_PHRASES:
        rest = rest.replace(phrase, " ")
    rest = _YEAR.sub(" ", rest)
    for label, pattern in SCREENS:
        if pattern.search(rest):
            raise CardError(f"{what} holds {label}: facts are screened free text")
    return text


def resolve_fact(facts: dict[str, dict], key: str, fmt: str | None) -> Resolved:
    if key not in facts:
        raise CardError(f"facts.yaml has no entry {key!r}")
    entry = facts[key]
    source = screen_free_text(str(entry["source"]), f"facts.yaml `{key}` source")
    value = entry.get("value")
    if value is None:
        return Resolved(NOT_SUPPLIED, f"facts.yaml `{key}`: not supplied yet ({source})")
    if isinstance(value, str):
        screen_free_text(value, f"facts.yaml `{key}`")
    return Resolved(format_value(value, fmt), f"facts.yaml `{key}`: {source}")
