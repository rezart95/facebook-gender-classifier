"""What a rendered card may never contain (spec 2c §8): a participant code, a P-ID, a small cell.

The two patterns are the leak guard's (tools/leak_guard_scan.py; a test keeps them equal), so a
card the renderer writes also passes the guard. People counts below MIN_CELL are never shown.
"""

from __future__ import annotations

import re

from fbgc_ml.cards.placeholders import CardError

CODE_PATTERN = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2,3}\d{2,5}(?![A-Za-z0-9])")
PID_PATTERN = re.compile(r"(?<![A-Za-z0-9])P\d{3,}(?![A-Za-z0-9])")
MIN_CELL = 5


def check_output(text: str) -> None:
    if PID_PATTERN.search(text):
        raise CardError("the rendered card contains a participant id (P-ID)")
    if CODE_PATTERN.search(text):
        raise CardError("the rendered card contains a code-shaped string")


def check_cell(count: int, what: str) -> int:
    if count < MIN_CELL:
        raise CardError(f"{what}: a count below {MIN_CELL} is never rendered")
    return count
