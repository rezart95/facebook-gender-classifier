"""The overall spread skips non-finite repetitions and says how many were finite."""

import numpy as np
import pandas as pd
import pytest

from fbgc_ml.evaluation.metrics import spread
from fbgc_ml.modern.repeat_tables import summary_tables

NAN = float("nan")


def test_a_spread_over_finite_repetitions_has_no_count() -> None:
    assert set(spread([0.6, 0.7, 0.8])) == {"mean", "sd", "p025", "p975"}


@pytest.mark.filterwarnings("error")
def test_non_finite_repetitions_are_skipped_and_the_finite_ones_counted() -> None:
    out = spread([0.6, NAN, 0.8, np.inf])
    assert out["mean"] == pytest.approx(0.7) and out["sd"] == pytest.approx(0.02**0.5)
    assert out["p025"] == pytest.approx(0.605) and out["p975"] == pytest.approx(0.795)
    assert out["n_finite"] == 2.0
    one = spread([0.6, NAN])
    assert one["mean"] == 0.6 and np.isnan(one["sd"]) and one["n_finite"] == 1.0


@pytest.mark.filterwarnings("error")
def test_all_non_finite_repetitions_stay_nan() -> None:
    out = spread([NAN, NAN])
    assert out["n_finite"] == 0.0
    assert all(np.isnan(out[stat]) for stat in ("mean", "sd", "p025", "p975"))


def test_a_repetition_with_one_class_leaves_the_overall_auc_defined() -> None:
    p = np.linspace(0.05, 0.95, 20)
    mixed = pd.DataFrame({"repeat": 0, "y": (p > 0.4).astype(int), "probability": p})
    single = pd.DataFrame({"repeat": 1, "y": 0, "probability": p})
    oof = pd.concat([mixed, single], ignore_index=True)
    oof["predicted"] = (oof["probability"] > 0.5).astype(int)
    metrics = summary_tables(oof)["metrics"]
    overall = metrics[metrics["repeat"].isna()].set_index("metric")["value"]
    assert overall["roc_auc.mean"] == 1.0 and overall["roc_auc.n_finite"] == 1.0
    assert "accuracy.n_finite" not in overall.index
