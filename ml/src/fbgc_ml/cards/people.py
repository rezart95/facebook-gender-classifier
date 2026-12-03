"""Participant counts for the cards (`{{people:...}}`), never below the smallest cell."""

from __future__ import annotations

import pandas as pd

from fbgc_ml.cards.placeholders import CardError
from fbgc_ml.cards.safety import check_cell


def count_people(people: pd.DataFrame, source: str, argument: str) -> tuple[int, int | None, str]:
    """(count, the total minus it where a total is shown, source note) for `argument`."""
    what, _, value = argument.partition(".")
    if what == "total":
        count = len(people)
    elif what in ("gender", "wave"):
        count = int((people[what].astype(str) == value).sum())
    elif what in ("has_messages", "has_survey"):
        count = int(people[what].astype(bool).sum())
    else:
        raise CardError(f"unknown people count {argument!r}")
    complement = None if what == "total" else len(people) - count
    table = (
        "data/synthetic/participants.csv"
        if source == "synthetic"
        else "the anonymized participants table (private zone)"
    )
    return check_cell(count, argument), complement, f"{table}: {argument.replace('.', ' = ')}"
