"""The one exception compute functions raise on purpose; the route turns it into a 422.

It crosses the process boundary as (code, message, details), so it holds plain values only.
"""

from __future__ import annotations

from typing import Any


class ComputeRefusalError(Exception):
    def __init__(self, code: str, message: str, details: Any = None) -> None:
        super().__init__(code, message, details)
        self.code = code
        self.message = message
        self.details = details
