"""The report's step() path lines: near ties of both paths, combined fits, the script's moves."""

import pandas as pd

from fbgc_ml.replication.report_step import (
    combined_fit_lines,
    near_tie_lines,
    script_path_lines,
)
from fbgc_ml.stepwise.step import StepRecord, StepResult
from fbgc_ml.stepwise.tables import current_model

START = StepRecord(0, "start", None, 300.0)
TIE_1 = "near tie at step 1: + a and + b differ by 0.0e+00 in AIC"
TIE_2 = "near tie at step 4: - a and + c differ by 2.0e-12 in AIC"
TIE_3 = "near tie at step 2: + d and + e differ by 1.0e-11 in AIC"


def combined(used: int) -> str:
    return f"using the {used}/254 rows from a combined fit"


def a_path(warnings, trace=(START,), stopped="best", terms=()) -> StepResult:
    frame = pd.DataFrame({"y": [0.0, 1.0, 0.0, 1.0, 1.0], "a": [1.0, 2.0, 3.0, 4.0, 6.0]})
    return StepResult(current_model(frame, "y", list(terms)), list(trace), stopped, warnings)


def test_every_near_tie_of_both_paths_is_listed() -> None:
    null = a_path([combined(250), TIE_1, combined(240), TIE_2])
    script = a_path([TIE_3])
    assert near_tie_lines({"step_null": null, "step_script": script}) == [
        f"- step() from null: {TIE_1}",
        f"- step() from null: {TIE_2}",
        f"- step() from the script's five-term model: {TIE_3}",
    ]
    assert near_tie_lines({"step_null": a_path([])}) == ["- step() from null: none"]


def test_repeated_combined_fit_warnings_collapse_to_one_line_per_path() -> None:
    null = a_path([combined(250), TIE_1, combined(240), combined(245)])
    lines = combined_fit_lines({"step_null": null, "step_script": a_path([])})
    expected = "- step() from null, add1 combined fit: using as few as 240/254 rows (3 rounds)"
    assert lines == [expected]


def test_the_script_path_prints_its_moves_and_the_refused_term() -> None:
    trace = [
        START,
        StepRecord(1, "+", "user_personal.incubo", 245.0),
        StepRecord(2, "-", "a_term", 244.0),
        StepRecord(3, "error", "msg_n_user", 240.0),
    ]
    script = a_path([], trace, "rows_changed", terms=["a"])
    text = "\n".join(script_path_lines({"step_script": script}))
    assert "stopped with rows_changed" in text
    assert "moves: + user_personal.incubo, - a_term, refused + msg_n_user" in text
    assert "final terms: a" in text
    assert script_path_lines({}) == []
