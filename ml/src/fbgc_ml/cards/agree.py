"""`{{agree:<alias>:<metric>:<thesis|calc>:<name>:<decimals>}}`: yes or no, did the rerun reproduce?

A rerun value is reproduced when it rounds to the thesis value at `decimals` places (half a unit
in the last place, as `fbgc_ml.replication.thesis.matches`). The card shows this instead of the
rerun's confusion cells, which count a handful of people and are never rendered.
"""

from __future__ import annotations

from fbgc_ml.cards.constants import thesis_value
from fbgc_ml.cards.derived import calculate
from fbgc_ml.cards.placeholders import CardError
from fbgc_ml.replication.thesis import matches


def parse(argument: str) -> tuple[str, str, str, str, int]:
    parts = argument.split(":")
    if len(parts) != 5 or not parts[4].isdigit():
        raise CardError(f"agree needs alias:metric:thesis|calc:name:decimals, got {argument!r}")
    alias, metric, kind, name, decimals = parts
    return alias, metric, kind, name, int(decimals)


def reference(kind: str, name: str) -> tuple[float, str]:
    if kind == "thesis":
        return thesis_value(name)
    if kind == "calc":
        try:
            return calculate(name)
        except KeyError as error:
            raise CardError(f"no calculation {name!r}") from error
    raise CardError(f"agree compares with thesis or calc, not {kind!r}")


def reproduced(value: float, kind: str, name: str, decimals: int) -> tuple[str, str]:
    printed, note = reference(kind, name)
    verdict = "yes" if matches(value, printed, decimals) else "no"
    return verdict, f"{note}, compared at {decimals} decimals"
