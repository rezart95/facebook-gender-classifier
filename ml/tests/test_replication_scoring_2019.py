"""The 2019 threshold grid, the metrics per cut, and scoring when no test row has a prediction."""

import numpy as np
import pandas as pd
import pytest

from fbgc_ml.replication.model_run import path_metrics
from fbgc_ml.replication.scoring import GRID_2019, best_thresholds, cut_metrics
from fbgc_ml.stepwise.step import StepRecord, StepResult
from fbgc_ml.stepwise.tables import current_model


def test_the_2019_grid_is_seq_0_4_to_0_43_by_0_001_with_both_ends() -> None:
    assert len(GRID_2019) == 31
    assert GRID_2019[0] == 0.4 and GRID_2019[-1] == 0.43 and 0.42 in GRID_2019.tolist()
    assert np.allclose(np.diff(GRID_2019), 0.001)


@pytest.mark.filterwarnings("error")
def test_no_scored_row_gives_nan_thresholds_without_an_error() -> None:
    y = pd.Series([1.0, 0.0, 0.0])
    unscored = pd.Series([np.nan, np.nan, np.nan])
    assert all(np.isnan(value) for value in best_thresholds(y, unscored))
    assert all(np.isnan(value) for value in best_thresholds(y, unscored, GRID_2019))


def test_cut_metrics_score_both_cuts_and_the_2019_grid() -> None:
    y = pd.Series([1.0, 0.0, 1.0, 0.0, 0.0])
    p = pd.Series([0.9, 0.2, 0.415, 0.3, 0.6])
    out = cut_metrics("nine_term", y, p)
    assert out["nine_term.tp_at_0.5"] == 1 and out["nine_term.fn_at_0.5"] == 1
    assert out["nine_term.tp_at_0.42"] == 1 and out["nine_term.accuracy_at_0.42"] == 0.6
    assert (out["nine_term.tuned_2019_low"], out["nine_term.tuned_2019_high"]) == (0.4, 0.414)
    assert out["nine_term.tuned_2019_accuracy"] == 0.8


def test_path_metrics_count_near_ties_and_an_empty_combined_frame() -> None:
    frame = pd.DataFrame({"y": [0.0, 1.0, 0.0, 1.0, 1.0], "a": [1.0, 2.0, 3.0, 4.0, 6.0]})
    warnings = [
        "using the 4/5 rows from a combined fit",
        "near tie at step 1: + a and + b differ by 0.0e+00 in AIC",
        "near tie at step 2: + c and - a differ by 1.0e-12 in AIC",
    ]
    model = current_model(frame, "y", [])
    start = [StepRecord(0, "start", None, 1.0)]
    result = StepResult(model, start, "empty_combined_frame", warnings)
    metrics = path_metrics("step_script", result)
    assert metrics["step_script.near_ties"] == 2.0
    assert metrics["step_script.empty_combined_frame"] == 1.0
