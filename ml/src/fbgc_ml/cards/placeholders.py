"""Placeholders in the card templates, their number formats, and the check on stray digits.

A placeholder is `{{source:argument}}` or `{{source:argument|format}}`, for example
`{{thesis:CONFUSION.0.42.tp}}` or `{{metric:replication_2026:test.accuracy_at_0.42|pct1}}`.
It sits on one line. Formats: `int`, `f0`..`f6` (decimals), `pct0`..`pct6` (times 100, with a
% sign), `yesno` (no for zero, yes above zero; never negative); without one, a whole number
prints as an integer and anything else with 4 significant digits.

No number may sit in a template outside a placeholder. Allowed, and only these: the years in
YEARS (not followed by a % sign), the section signs in SECTIONS, the milestone names in
MILESTONES, and inline code spans and link targets that hold more than digits (column names
such as `msg_freq_ore.04`, file paths). Ordered-list markers are not allowed: a marker is a
number. A year, section or milestone a template needs is added to its constant, on purpose.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from math import isfinite

PLACEHOLDER = re.compile(r"\{\{([a-z0-9_]+):([^{}|\n]+?)(?:\|([a-z0-9]+))?\}\}")
FORMAT = re.compile(r"(int|f[0-6]|pct[0-6]|yesno)")
YEARS = (2015, 2017, 2019, 2026)  # every year the templates name
SECTIONS = ("3.4",)  # every section sign the templates use
MILESTONES = ("2b",)  # every milestone name the templates use
NUMBER_ONLY = re.compile(r"[\d.,%\s-]*")  # a span or target with no word in it
CODE_SPAN = re.compile(r"`[^`\n]*`")
LINK_TARGET = re.compile(r"\]\(([^)\s]*)\)")
BARE_FORMS = (
    re.compile(rf"(?<![\d.])(?:{'|'.join(map(str, YEARS))})(?![\d%])(?!\.\d|\s*%)"),
    re.compile(rf"§(?:{'|'.join(map(re.escape, SECTIONS))})(?!\d|\.\d)"),
    re.compile(rf"\b(?:{'|'.join(MILESTONES)})\b"),
)


class CardError(ValueError):
    """A template, a source or a rendered card breaks a card rule."""


@dataclass(frozen=True)
class Placeholder:
    text: str  # the whole `{{...}}`
    source: str
    argument: str
    fmt: str | None


def parse_placeholder(match: re.Match[str]) -> Placeholder:
    fmt = match.group(3)
    if fmt is not None and not FORMAT.fullmatch(fmt):
        raise CardError(f"unknown format {fmt!r} in {match.group(0)}")
    return Placeholder(match.group(0), match.group(1), match.group(2).strip(), fmt)


def placeholders(template: str) -> list[Placeholder]:
    return [parse_placeholder(match) for match in PLACEHOLDER.finditer(template)]


def _keep_words(match: re.Match[str]) -> str:
    """Blank a code span or link target unless it is only digits and punctuation."""
    body = match.group(match.lastindex or 0).strip("`")
    return match.group(0) if NUMBER_ONLY.fullmatch(body) else " "


def stray_digits(template: str) -> list[str]:
    """Lines (numbered from 1) that hold a digit outside placeholders and the allowed forms."""
    text = PLACEHOLDER.sub(" ", template)
    text = CODE_SPAN.sub(_keep_words, text)
    text = LINK_TARGET.sub(_keep_words, text)
    for pattern in BARE_FORMS:
        text = pattern.sub(" ", text)
    if "{{" in text:
        raise CardError("a malformed placeholder is left in the template")
    original = template.split("\n")
    return [
        f"line {number}: {original[number - 1].strip()}"
        for number, line in enumerate(text.split("\n"), start=1)
        if re.search(r"\d", line)
    ]


def format_value(value: float | int | str, fmt: str | None) -> str:
    if isinstance(value, str):
        if fmt is not None:
            raise CardError(f"text {value!r} cannot take the number format {fmt!r}")
        return value
    if isinstance(value, bool):
        raise CardError(f"a boolean ({value!r}) is not a number")
    number = float(value)
    if not isfinite(number):
        raise CardError(f"{number!r} is not a finite number")
    if fmt is None:
        return f"{int(number)}" if number.is_integer() else f"{number:.4g}"
    if fmt == "yesno":
        if number < 0:
            raise CardError(f"{number!r} is negative: not a yes or no")
        return "yes" if number > 0 else "no"
    if fmt == "int":
        if not number.is_integer():
            raise CardError(f"{number!r} is not a whole number")
        return f"{int(number)}"
    if fmt.startswith("pct"):
        return f"{number * 100:.{int(fmt[3:])}f}%"
    return f"{number:.{int(fmt[1:])}f}"
