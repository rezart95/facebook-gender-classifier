"""Shared response pieces: a nullable number (NaN and +-inf become null) and a list of items."""

from __future__ import annotations

import math
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator


def nan_to_none(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float | int) and not isinstance(value, bool) and not math.isfinite(value):
        return None
    return value


Number = Annotated[float | None, BeforeValidator(nan_to_none)]
OptionalInt = Annotated[int | None, BeforeValidator(nan_to_none)]


class Items[T](BaseModel):
    items: list[T]
