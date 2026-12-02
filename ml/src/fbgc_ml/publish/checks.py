"""Table checks of the 2026 results before publishing (counts only, never ids).

- A 2026-era importance row names a catalogue key (2019-era stability runs keep 2019 names).
- `predictions` holds at most one probability per (pid, repeat), the API's contract.
"""

from __future__ import annotations

from fbgc_core.catalogue import default_catalogue
from fbgc_ml.results.folder import RunResults


def table_problems(results: RunResults) -> list[str]:
    problems = []
    importance = results.tables.get("importance")
    if importance is not None and results.run["era"] == "2026":
        unknown = set(importance["feature_key"].astype(str)) - set(default_catalogue().keys())
        if unknown:
            problems.append(f"{len(unknown)} importance feature keys are not catalogue keys")
    predictions = results.tables.get("predictions")
    if predictions is not None:
        repeated = int(predictions.duplicated(["pid", "repeat"]).sum())
        if repeated:
            problems.append(f"{repeated} predictions repeat a (pid, repeat)")
    return [f"{results.run_id}: {problem}" for problem in problems]
