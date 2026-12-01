"""step() warns when the chosen move is a floating-point tie with the runner-up."""

import numpy as np
import pandas as pd

from fbgc_ml.stepwise.ranking import near_tie_warning
from fbgc_ml.stepwise.step import stepwise
from fbgc_ml.stepwise.tables import Candidate

NAN = float("nan")


def collinear_frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    a, b, c = rng.normal(size=(3, 300))
    logit = 1.2 * a + 0.9 * b - 0.4 * c
    y = (rng.uniform(size=300) < 1 / (1 + np.exp(-logit))).astype(float)
    return pd.DataFrame({"y": y, "a": a, "b": b, "s": a + b, "c": c})


def test_exactly_collinear_candidates_get_a_near_tie_warning() -> None:
    result = stepwise(collinear_frame(), "y", ["a", "b", "s", "c"], start=["a"])
    ties = [text for text in result.warnings if text.startswith("near tie at step 1: ")]
    assert len(ties) == 1
    assert ties[0].startswith("near tie at step 1: + b and + s differ by ")
    assert ties[0].endswith(" in AIC")
    assert result.trace[1].feature_key == "b"  # the move itself is unchanged


def test_no_warning_without_a_tie() -> None:
    result = stepwise(collinear_frame(), "y", ["a", "b", "c"], start=["a"])
    assert result.warnings == []


def test_the_warning_needs_the_best_two_rows_within_tolerance() -> None:
    none = Candidate("none", None, NAN, 10.0, 12.0)
    first = Candidate("+", "x", 1.0, 8.0, 100.0)
    near = Candidate("-", "y", 1.0, 8.0, 100.0 + 1e-9)
    far = Candidate("+", "z", 1.0, 8.0, 100.0 + 1e-6)
    assert near_tie_warning(2, [none, first, near, far], first) == (
        "near tie at step 2: + x and - y differ by 1.0e-09 in AIC"
    )
    assert near_tie_warning(2, [none, first, far], first) is None
    assert near_tie_warning(2, [none, first, near], None) is None  # <none> won: no move


def test_zero_df_rows_and_nan_rows_are_not_runners_up() -> None:
    none = Candidate("none", None, NAN, 10.0, 120.0)
    first = Candidate("+", "x", 1.0, 8.0, 100.0)
    aliased = Candidate("+", "s", 0.0, 8.0, 100.0)
    broken = Candidate("+", "q", 1.0, NAN, NAN)
    assert near_tie_warning(1, [none, first, aliased, broken], first) is None
