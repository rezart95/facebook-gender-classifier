"""Which row step() takes from a drop1/add1 table, and when that choice is only float noise."""

from __future__ import annotations

import math

from fbgc_ml.stepwise.tables import Candidate

TIE_TOLERANCE = 1e-10  # relative: collinear candidates tie up to floating-point noise
NEAR_TIE = "near tie at step "  # how every near-tie warning starts


def _order_key(item: tuple[int, Candidate]) -> tuple[bool, float, int]:
    index, row = item
    return (math.isnan(row.aic), row.aic, index)


def _ranked(rows: list[Candidate]) -> list[Candidate]:
    """The rows after zero-df removal, in R's `order(aod$AIC)` order."""
    kept = [row for row in rows if row.action == "none" or row.df != 0]
    return [row for _, row in sorted(enumerate(kept), key=_order_key)]


def choose_move(rows: list[Candidate]) -> Candidate | None:
    """The first row of R's `order(aod$AIC)` after zero-df rows are dropped; None for <none>."""
    ranked = _ranked(rows)
    if not ranked or ranked[0].action == "none":
        return None
    return ranked[0]


def near_tie_warning(number: int, rows: list[Candidate], move: Candidate | None) -> str | None:
    """Say so when the best two non-<none> rows tie up to float noise and the best was taken.

    Exactly collinear candidates (a total and its parts) give the same fit, so R and this port
    can pick different names; the move taken is never changed.
    """
    if move is None:
        return None
    best, *rest = [row for row in _ranked(rows) if row.action != "none"]
    if best is not move or not rest:
        return None
    delta = abs(best.aic - rest[0].aic)
    if not delta <= TIE_TOLERANCE * max(1.0, abs(best.aic)):
        return None
    labels = f"{best.action} {best.term} and {rest[0].action} {rest[0].term}"
    return f"{NEAR_TIE}{number}: {labels} differ by {delta:.1e} in AIC"
