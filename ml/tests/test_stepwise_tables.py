"""drop1 and add1 tables against R 4.6.2, at every accepted state of every step fixture.

The missing-value fixtures pin add1's combined frame: candidates are compared on the rows
where every candidate is observed, then shifted to the current model's AIC.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fbgc_ml.stepwise.tables import add_table, current_model, drop_table

R_STEP = Path(__file__).parent / "data" / "r" / "step"
CASES = sorted(path.stem for path in R_STEP.glob("*.json"))
RTOL = 1e-6


def fixture(name: str) -> dict:
    return json.loads((R_STEP / f"{name}.json").read_text(encoding="utf-8"))


def frame_of(case: dict) -> pd.DataFrame:
    return pd.DataFrame({k: np.array(v, dtype=float) for k, v in case["data"].items()})


def assert_table(rows: list, expected: dict) -> None:
    labels = [row.label for row in rows]
    assert labels == expected["rows"]
    aic = [np.nan if v is None else v for v in expected["aic"]]
    df = [np.nan if v is None else v for v in expected["df"]]
    np.testing.assert_allclose([row.aic for row in rows], aic, rtol=RTOL)
    np.testing.assert_allclose([row.df for row in rows], df)


@pytest.mark.parametrize("name", CASES)
def test_tables_match_r_at_every_state(name: str) -> None:
    case = fixture(name)
    frame = frame_of(case)
    for state in case["states"]:
        model = current_model(frame, "y", state["terms"])
        assert model.fit.n == state["n"]
        assert model.fit.aic == pytest.approx(state["aic"], rel=RTOL)
        if state["drop"] is not None:
            assert_table(drop_table(frame, "y", model), state["drop"])
        if state["add"] is not None:
            candidates = [t for t in case["scope"] if t not in state["terms"]]
            rows, _ = add_table(frame, "y", model, candidates)
            assert_table(rows, state["add"])


def test_add1_uses_the_rows_where_every_candidate_is_observed() -> None:
    case = fixture("synthetic_missing_unused")
    frame = frame_of(case)
    model = current_model(frame, "y", [])
    rows, used = add_table(frame, "y", model, case["scope"])
    assert (model.fit.n, used) == (254, 222)
    assert rows[0].aic == pytest.approx(model.fit.aic)


def test_dropping_either_of_two_aliased_terms_has_zero_df() -> None:
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({"a": rng.normal(size=50), "y": (rng.uniform(size=50) < 0.4) * 1.0})
    frame["twice"] = 2.0 * frame["a"]
    model = current_model(frame, "y", ["a", "twice"])
    rows = drop_table(frame, "y", model)
    assert [row.df for row in rows[1:]] == [0.0, 0.0]  # the other term keeps the rank
