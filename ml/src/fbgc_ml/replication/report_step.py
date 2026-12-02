"""The report's lines on the two step() paths: combined fits, the script's moves, near ties.

Terms are 2019 column names, which the report may print; never a value, a code or a P-ID.
"""

from __future__ import annotations

import re

from fbgc_ml.stepwise.ranking import NEAR_TIE
from fbgc_ml.stepwise.step import StepRecord, StepResult

PATH_NAMES = {
    "step_null": "step() from null",
    "step_script": "step() from the script's five-term model",
}
COMBINED_FIT = re.compile(r"using the (\d+)/(\d+) rows from a combined fit")


def combined_fit_lines(paths: dict[str, StepResult]) -> list[str]:
    """One line per path: the fewest rows add1's combined frame had, and in how many rounds."""
    lines = []
    for key, name in PATH_NAMES.items():
        path = paths.get(key)
        found = [] if path is None else [COMBINED_FIT.fullmatch(text) for text in path.warnings]
        counts = [(int(match[1]), int(match[2])) for match in found if match is not None]
        if counts:
            used, total = min(counts)
            rounds = f"{len(counts)} round{'' if len(counts) == 1 else 's'}"
            lines.append(
                f"- {name}, add1 combined fit: using as few as {used}/{total} rows ({rounds})"
            )
    return lines


def move_text(record: StepRecord, kept: list[str]) -> str:
    """`+ term` or `- term`; the move R refused (rows changed) as `refused + term`."""
    if record.action != "error":
        return f"{record.action} {record.feature_key}"
    return f"refused {'-' if record.feature_key in kept else '+'} {record.feature_key}"


def script_path_lines(paths: dict[str, StepResult]) -> list[str]:
    script = paths.get("step_script")
    if script is None:
        return []
    moves = ", ".join(move_text(record, script.model.terms) for record in script.trace[1:])
    terms = ", ".join(script.model.terms) or "(none)"
    return [
        f"- {PATH_NAMES['step_script']}: stopped with {script.stopped}; "
        f"moves: {moves or '(none)'}; final terms: {terms}"
    ]


def near_tie_lines(paths: dict[str, StepResult]) -> list[str]:
    """Every near tie of each path that ran (the move taken may differ from R's by name)."""
    lines = []
    for key, name in PATH_NAMES.items():
        path = paths.get(key)
        if path is not None:
            ties = [text for text in path.warnings if text.startswith(NEAR_TIE)]
            lines += [f"- {name}: {tie}" for tie in ties] or [f"- {name}: none"]
    return lines
