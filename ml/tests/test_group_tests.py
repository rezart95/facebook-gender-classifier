"""The M vs F table (then and now) and the chapter-1 statistics."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fbgc_ml.stats.adjust import holm
from fbgc_ml.stats.group_tests import group_tests, then_test
from fbgc_ml.stats.hand_tests import hand_metric_frame, hand_metrics

STATS = json.loads((Path(__file__).parent / "data/r/stats.json").read_text(encoding="utf-8"))


def two_groups(m: list[float], f: list[float]) -> tuple[pd.Series, pd.Series]:
    values = pd.Series(m + f)
    label = pd.Series([1.0] * len(m) + [0.0] * len(f))
    return values, label


def test_then_test_follows_the_thesis_decision_rule() -> None:
    rng = np.random.default_rng(3)
    m, f = rng.normal(0, 1, 60), rng.normal(0.5, 1, 200)
    assert then_test(m, f)[0] == "student"
    assert then_test(m, rng.normal(0.5, 4, 200))[0] == "welch"
    assert then_test(rng.exponential(1, 60), rng.exponential(2, 200))[0] == "mann_whitney"


def test_the_r_fixture_variable_takes_the_r_route() -> None:
    case = STATS["share"]
    normal = min(case["shapiro_m"]["p_value"], case["shapiro_f"]["p_value"]) >= 0.05
    equal = case["var_test"]["p_value"] >= 0.05
    expected = ("student" if equal else "welch") if normal else "mann_whitney"
    name, stat, _ = then_test(np.array(case["m"]), np.array(case["f"]))
    assert name == expected
    key = {"student": "student", "welch": "welch", "mann_whitney": "wilcox"}[name]
    assert stat == pytest.approx(case[key]["statistic"], rel=1e-6)


def test_the_table_lists_skipped_features_and_adjusts_within_families() -> None:
    rng = np.random.default_rng(4)
    label = pd.Series([1.0] * 30 + [0.0] * 90 + [np.nan] * 5)
    features = pd.DataFrame(
        {
            "a": rng.normal(size=125) + label.fillna(0).to_numpy(),
            "b": rng.normal(size=125),
            "c": np.ones(125),
            "d": np.where(label == 1.0, np.nan, rng.normal(size=125)),
        }
    )
    table = group_tests(features, label, {"a": "x", "b": "x", "c": "y", "d": "y"}, resamples=200)
    assert table["feature_key"].tolist() == ["a", "b", "c", "d"]
    assert table["then_test"].tolist()[2:] == ["skipped", "skipped"]
    assert table.loc[0, "n_m"] == 30 and table.loc[0, "n_f"] == 90
    assert table.loc[0, "g"] > 0 and table.loc[0, "rb"] > 0
    tested = table["p_mw"].notna()
    assert (table.loc[tested, "p_holm"] >= table.loc[tested, "p_mw"]).all()
    p_ab = table.loc[:1, "p_mw"].to_numpy()
    assert table.loc[:1, "p_holm_family"].tolist() == pytest.approx(holm(p_ab).tolist())
    assert np.isnan(table.loc[2, "p_holm_family"])  # family y has no tested feature


def test_hand_metrics_reproduce_the_r_tests() -> None:
    case = STATS["share"]
    values, label = two_groups(case["m"], case["f"])
    metrics = dict(hand_metrics("s1_1", values, label))
    assert metrics["s1_1.student.t"] == pytest.approx(case["student"]["statistic"], rel=1e-9)
    assert metrics["s1_1.student.df1"] == len(case["m"]) + len(case["f"]) - 2
    assert metrics["s1_1.var_test.f"] == pytest.approx(case["var_test"]["statistic"], rel=1e-9)
    assert metrics["s1_1.shapiro_all.w"] == pytest.approx(
        case["shapiro_all"]["statistic"], rel=1e-5
    )
    mean, sd = metrics["s1_1.mean"], metrics["s1_1.sd"]
    assert metrics["s1_1.reference_range_low"] == pytest.approx(mean - 1.959963985 * sd)
    assert metrics["s1_1.mean_ci_high"] - mean < 0.1 * (metrics["s1_1.reference_range_high"] - mean)


def test_section_1_3_is_tested_on_the_log_scale() -> None:
    case = STATS["per_contact_log"]
    values, label = two_groups(list(np.exp(case["m"])), list(np.exp(case["f"])))
    frame = hand_metric_frame({"s1_3": values}, label).set_index("metric")["value"]
    assert frame["s1_3.welch.t"] == pytest.approx(case["welch"]["statistic"], rel=1e-6)
    assert frame["s1_3.wilcox.w"] == pytest.approx(case["wilcox"]["statistic"])
