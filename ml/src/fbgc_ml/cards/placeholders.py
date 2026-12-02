"""Placeholders in the card templates, their number formats, and the check on stray digits.

A placeholder is `{{source:argument}}` or `{{source:argument|format}}`, for example
`{{thesis:CONFUSION.0.42.tp}}` or `{{metric:replication_2026:test.accuracy_at_0.42|pct1}}`.
Formats: `int`, `f0`..`f6` (decimals), `pct0`..`pct6` (times 100, with a % sign); without
one, a whole number prints as an integer and anything else with 4 significant digits.

No number may sit in a template outside a placeholder. Allowed: years (1900-2099), section
signs (§1.3), ordered-list markers, milestone names (1b, 2b, part 4), inline code spans
(column names such as `msg_freq_ore.04`) and link targets.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

PLACEHOLDER = re.compile(r"\{\{([a-z0-9_]+):([^{}|]+?)(?:\|([a-z0-9]+))?\}\}")
FORMAT = re.compile(r"(int|f[0-6]|pct[0-6])")
ALLOWED_DIGITS = (
    re.compile(r"`[^`\n]*`"),  # inline code: names, never numbers
    re.compile(r"\]\([^)\s]*\)"),  # link targets
    re.compile(r"(?<![\d.])(?:19|20)\d\d(?![\d.])"),  # years
    re.compile(r"§\d+(?:\.\d+)*"),  # section numbers
    re.compile(r"(?m)^[ \t]*\d+\.[ \t]"),  # ordered-list markers
    re.compile(r"\b[1-4][a-c]\b"),  # milestones: 1b, 2b, 2c
    re.compile(r"\b[Pp]art \d\b"),
)


class CardError(ValueError):
    """A template, a source or a rendered card breaks a card rule."""


@dataclass(frozen=True)
class Placeholder:
    text: str  # the whole `{{...}}`
    source: str
    argument: str
    fmt: str | None


def placeholders(template: str) -> list[Placeholder]:
    found = []
    for match in PLACEHOLDER.finditer(template):
        fmt = match.group(3)
        if fmt is not None and not FORMAT.fullmatch(fmt):
            raise CardError(f"unknown format {fmt!r} in {match.group(0)}")
        found.append(Placeholder(match.group(0), match.group(1), match.group(2).strip(), fmt))
    return found


def stray_digits(template: str) -> list[str]:
    """Lines (numbered from 1) that hold a digit outside placeholders and the allowed forms."""
    text = PLACEHOLDER.sub(" ", template)
    for pattern in ALLOWED_DIGITS:
        text = pattern.sub(" ", text)
    if "{{" in text:
        raise CardError("a malformed placeholder is left in the template")
    return [
        f"line {number}: {line.strip()}"
        for number, line in enumerate(text.splitlines(), start=1)
        if re.search(r"\d", line)
    ]


def format_value(value: float | int | str, fmt: str | None) -> str:
    if isinstance(value, str):
        return value
    number = float(value)
    if fmt is None:
        return f"{int(number)}" if number.is_integer() else f"{number:.4g}"
    if fmt == "int":
        if not number.is_integer():
            raise CardError(f"{number!r} is not a whole number")
        return f"{int(number)}"
    if fmt.startswith("pct"):
        return f"{number * 100:.{int(fmt[3:])}f}%"
    return f"{number:.{int(fmt[1:])}f}"
