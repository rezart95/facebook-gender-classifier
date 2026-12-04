"""A metric some repetitions could not compute: stated with both counts, never averaged.

2b writes `<metric>.n_finite` (how many repetitions gave a finite value) only when some did not,
for example a calibration line when the predictions saturate. A cell citing that metric (itself
or the part before its last dot) then reads "undefined in R-k of R repetitions", or "undefined
in every repetition" when k is 0: k is the n_finite row and R the run's `params.repetitions`,
so both numbers come from the run and the cell is footnoted like any other value. Anything
else is refused: a k that is not a whole number from 0 to below R, a run without a whole
repetitions parameter, two n_finite rows for one name, and comparing the metric with the thesis.
A cited name that is itself an n_finite row is an ordinary number.
"""

from __future__ import annotations

from math import isfinite

from fbgc_ml.cards.placeholders import CardError
from fbgc_ml.cards.render import Resolved
from fbgc_ml.cards.run_params import run_param

N_FINITE = ".n_finite"
UNDEFINED = "undefined in "


def undefined_cell(record: dict, name: str, metrics: dict[str, float]) -> Resolved | None:
    """The statement for `name` when its metric has an n_finite row; None when it has none."""
    if name.endswith(N_FINITE):
        return None
    stems = [s for s in dict.fromkeys((name, name.rpartition(".")[0])) if s]
    rows = [stem + N_FINITE for stem in stems if stem + N_FINITE in metrics]
    if not rows:
        return None
    run_id = record["run_id"]
    if len(rows) > 1:
        raise CardError(f"run {run_id} has {rows} for {name!r}: one n_finite row, or none")
    row = rows[0]
    repetitions, _ = run_param(record, "repetitions")
    finite = float(metrics[row])
    if not (isfinite(finite) and finite.is_integer() and 0 <= finite < repetitions):
        raise CardError(
            f"run {run_id}: `{row}` is not a whole count below the {repetitions} repetitions"
        )
    undefined = repetitions - int(finite)
    text = (
        f"{UNDEFINED}every repetition"
        if undefined == repetitions
        else f"{UNDEFINED}{undefined} of {repetitions} repetitions"
    )
    stem = row.removesuffix(N_FINITE)
    note = (
        f"run `{run_id}`, metric `{row}` and run.json `params.repetitions` "
        f"(`{stem}` was undefined in some repetitions, so no mean is shown)"
    )
    return Resolved(text, note)


def refuse_comparison(found: Resolved, argument: str) -> None:
    """An undefined metric has no value to compare with the thesis."""
    if found.text.startswith(UNDEFINED):
        raise CardError(f"agree:{argument} cites a metric with no value: {found.note}")
