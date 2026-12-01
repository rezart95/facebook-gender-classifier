"""The step() port against R 4.6.2: the move sequence exactly, every AIC to 1e-6 relative."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fbgc_ml.stepwise.step import ROWS_CHANGED, choose_move, stepwise
from fbgc_ml.stepwise.tables import Candidate

R_STEP = Path(__file__).parent / "data" / "r" / "step"
CASES = sorted(path.stem for path in R_STEP.glob("*.json"))
RTOL = 1e-6


def fixture(name: str) -> dict:
    return json.loads((R_STEP / f"{name}.json").read_text(encoding="utf-8"))


def run(case: dict):
    frame = pd.DataFrame({k: np.array(v, dtype=float) for k, v in case["data"].items()})
    return stepwise(frame, "y", case["scope"], start=case["start_terms"])


@pytest.mark.parametrize("name", CASES)
def test_the_accepted_models_match_r(name: str) -> None:
    case = fixture(name)
    result = run(case)
    accepted = [r for r in result.trace if r.action != "error"]
    if result.stopped == "aic_not_improved":
        accepted = accepted[:-1]  # R returns that model but does not count it as a step
    assert len(accepted) == len(case["states"])
    terms: list[str] = list(case["start_terms"])
    for record, state in zip(accepted, case["states"], strict=True):
        if record.action == "+":
            terms.append(record.feature_key)
        elif record.action == "-":
            terms.remove(record.feature_key)
        assert terms == state["terms"]
        assert record.aic == pytest.approx(state["aic"], rel=RTOL)


@pytest.mark.parametrize("name", CASES)
def test_the_outcome_matches_r(name: str) -> None:
    case = fixture(name)
    result = run(case)
    if case["error"] is not None:
        assert result.stopped == "rows_changed"
        assert result.error == case["error"] == ROWS_CHANGED
        assert result.trace[-1].action == "error"
        return
    assert result.error is None
    assert result.model.terms == case["final_terms"]
    assert result.model.fit.aic == pytest.approx(case["final_aic"], rel=RTOL)
    moves = [f"{r.action} {r.feature_key}" for r in result.trace[1:]]
    if result.stopped == "aic_not_improved":
        moves = moves[:-1]
    assert moves == case["anova_steps"][1:]


def test_r_keeps_a_refit_that_did_not_improve_the_aic() -> None:
    result = run(fixture("synthetic_missing_unused"))
    assert result.stopped == "aic_not_improved"
    assert result.model.terms == ["wall_status_updates"]
    assert result.trace[-1].aic > result.trace[0].aic
    assert "using the 222/254 rows from a combined fit" in result.warnings


def test_ties_keep_table_order_and_nan_goes_last() -> None:
    none = Candidate("none", None, float("nan"), 10.0, 12.0)
    first = Candidate("+", "a", 1.0, 8.0, 11.0)
    second = Candidate("+", "b", 1.0, 8.0, 11.0)
    broken = Candidate("+", "c", 1.0, float("nan"), float("nan"))
    assert choose_move([none, broken, first, second]) == first
    assert choose_move([none, Candidate("+", "z", 0.0, 1.0, 1.0)]) is None


def test_a_start_term_outside_the_scope_is_refused() -> None:
    frame = pd.DataFrame({"y": [0.0, 1.0, 0.0, 1.0], "a": [1.0, 2.0, 3.0, 5.0]})
    with pytest.raises(ValueError, match="upper scope"):
        stepwise(frame, "y", ["b"], start=["a"])
