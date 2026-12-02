"""step() with no complete row for the add1 candidates: R's glm.fit errors, the port stops."""

import numpy as np
import pandas as pd
import pytest

from fbgc_ml.stepwise.step import stepwise


def disjoint_frame() -> pd.DataFrame:
    """`b` is observed only in the first half and `c` only in the second: no row has both."""
    rng = np.random.default_rng(11)
    a, b, c = rng.normal(size=(3, 120))
    y = (rng.uniform(size=120) < 1 / (1 + np.exp(-a))).astype(float)
    b[60:] = np.nan
    c[:60] = np.nan
    return pd.DataFrame({"y": y, "a": a, "b": b, "c": c})


@pytest.mark.filterwarnings("error")
def test_an_empty_combined_frame_stops_with_the_current_model() -> None:
    frame = disjoint_frame()
    result = stepwise(frame, "y", ["a", "b", "c"])
    assert result.stopped == "empty_combined_frame"
    assert result.model.terms == [] and result.model.fit.n == 120
    assert [record.action for record in result.trace] == ["start"]


@pytest.mark.filterwarnings("error")
def test_the_stop_keeps_the_start_model() -> None:
    frame = disjoint_frame()
    result = stepwise(frame, "y", ["a", "b", "c"], start=["a"])
    assert result.stopped == "empty_combined_frame"
    assert result.model.terms == ["a"]
