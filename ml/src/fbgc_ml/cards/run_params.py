"""Run parameters a card may show (`{{param:alias:name}}`), read from the run's run.json.

Only resampling sizes are listed: how many repetitions, folds, permutations or bootstraps
stand behind a mean or a p value. They count resamples, never people, and must be whole numbers.
"""

from __future__ import annotations

from fbgc_ml.cards.placeholders import CardError

RUN_PARAMS = frozenset({"repetitions", "outer_folds", "inner_folds", "permutations", "bootstraps"})


def run_param(record: dict, name: str) -> tuple[int, str]:
    if name not in RUN_PARAMS:
        raise CardError(f"{name!r} is not a parameter the cards show ({sorted(RUN_PARAMS)})")
    run_id = record["run_id"]
    value = (record.get("params") or {}).get(name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise CardError(f"run {run_id}: `params.{name}` is not a whole number")
    return value, f"run `{run_id}`, run.json `params.{name}`"
