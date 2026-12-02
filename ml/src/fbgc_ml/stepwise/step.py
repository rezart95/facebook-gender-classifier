"""A port of R's `step(fit, scope, direction = "both", k = 2)` for binomial fits (stats add.R).

Each round: drop1 on the current terms (a zero-df drop is taken at once, the last such term);
otherwise drop1 and add1 rows together, zero-df rows removed, ordered by AIC with R's stable
`order()` (ties keep <none>, drops, adds in table order; NaN last). <none> first: stop.
After a move the model is refitted on its own rows:
- if that changes the number of rows in use, R stops with an error ("number of rows in use has
  changed: remove missing values?") and returns no model; the port records the error and keeps
  the last accepted model;
- if the refit's AIC is not below the previous AIC by more than 1e-7, R stops *and returns the
  refitted model anyway*; the port does the same and says so in `stopped`.
If add1's combined frame has no complete row, R's glm.fit cannot fit it and step() errors; the
port stops with "empty_combined_frame" and keeps the current model.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import pandas as pd

from fbgc_ml.stepwise.ranking import choose_move, near_tie_warning
from fbgc_ml.stepwise.tables import (
    Candidate,
    CurrentModel,
    add_table,
    current_model,
    drop_table,
)

ROWS_CHANGED = "number of rows in use has changed: remove missing values?"
AIC_TOLERANCE = 1e-7
EMPTY_COMBINED_FRAME = "empty_combined_frame"


@dataclass(frozen=True)
class StepRecord:
    step: int
    action: str  # "start", "+", "-" or "error" (the move R refused)
    feature_key: str | None
    aic: float


@dataclass
class StepResult:
    model: CurrentModel
    trace: list[StepRecord]
    stopped: str  # "best", "aic_not_improved", "rows_changed", "empty_combined_frame",
    # "no_candidates" or "max_steps"
    warnings: list[str] = field(default_factory=list)

    @property
    def error(self) -> str | None:
        return ROWS_CHANGED if self.stopped == "rows_changed" else None


def _round(
    frame: pd.DataFrame,
    response: str,
    model: CurrentModel,
    scope: Sequence[str],
    warnings: list[str],
    number: int,
) -> Candidate | str:
    """One round of step(): the chosen move, or why step() stops."""
    drops = drop_table(frame, response, model) if model.terms else []
    zero_df = [row for row in drops[1:] if row.df == 0]
    if zero_df:
        return zero_df[-1]
    to_add = [term for term in scope if term not in model.terms]
    rows = list(drops)
    if to_add:
        adds, used = add_table(frame, response, model, to_add)
        if used == 0:
            return EMPTY_COMBINED_FRAME
        if used < model.fit.n:
            warnings.append(f"using the {used}/{model.fit.n} rows from a combined fit")
        rows = rows + adds[1:] if rows else adds
    if not rows:
        return "no_candidates"
    move = choose_move(rows)
    if (tie := near_tie_warning(number, rows, move)) is not None:
        warnings.append(tie)
    return "best" if move is None else move


def stepwise(
    frame: pd.DataFrame,
    response: str,
    scope: Sequence[str],
    start: Sequence[str] = (),
    max_steps: int = 1000,
) -> StepResult:
    """Run step() from the model `response ~ start` within the upper scope `scope`."""
    outside = [term for term in start if term not in scope]
    if outside:
        raise ValueError(f"upper scope has terms not included in model: {outside}")
    model = current_model(frame, response, start)
    n = model.fit.n
    trace = [StepRecord(0, "start", None, model.fit.aic)]
    warnings: list[str] = []
    for number in range(1, max_steps + 1):
        move = _round(frame, response, model, scope, warnings, number)
        if isinstance(move, str):
            return StepResult(model, trace, move, warnings)
        assert move.term is not None
        terms = (
            [*model.terms, move.term]
            if move.action == "+"
            else [term for term in model.terms if term != move.term]
        )
        refit = current_model(frame, response, terms)
        if refit.fit.n != n:
            trace.append(StepRecord(number, "error", move.term, move.aic))
            return StepResult(model, trace, "rows_changed", warnings)
        trace.append(StepRecord(number, move.action, move.term, refit.fit.aic))
        previous, model = model, refit
        if refit.fit.aic >= previous.fit.aic + AIC_TOLERANCE:
            return StepResult(model, trace, "aic_not_improved", warnings)
    return StepResult(model, trace, "max_steps", warnings)
