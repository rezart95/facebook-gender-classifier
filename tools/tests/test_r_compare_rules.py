"""The tolerances of spec 2c §3.1/§3.3 and which metrics R must reproduce."""

import math

import pytest
from r_compare_rules import (
    DESCRIPTIVE,
    DRIFT,
    EXACT,
    FIT,
    ODDS_RATIO,
    P_VALUE,
    SHAPIRO_W,
    close,
    metric_tolerance,
)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("data.candidates", EXACT),
        ("test.tp_at_0.42", EXACT),
        ("test.tuned_threshold_low", EXACT),
        ("cv.threshold", EXACT),
        ("glm.warning_fitted_zero_one", EXACT),
        ("model.n_used", EXACT),
        ("model.aic", FIT),
        ("separation.max_abs_z", FIT),
        ("step_null.final_aic", FIT),
        ("step_script.moves", EXACT),
        ("or.msg_hour_04", ODDS_RATIO),
        ("or01.wall_hour_00", ODDS_RATIO),
        ("s1_1.mean", DESCRIPTIVE),
        ("s1_3.reference_range_low", DESCRIPTIVE),
        ("s1_2.shapiro_m.w", SHAPIRO_W),
        ("s1_2.shapiro_m.p", P_VALUE),
        ("s1_1.student.t", FIT),
        ("s1_1.var_test.df2", FIT),
        ("s1_3.wilcox.p", P_VALUE),
    ],
)
def test_metric_tolerances(name: str, expected: object) -> None:
    assert metric_tolerance(name) == expected


@pytest.mark.parametrize(
    "name",
    [
        "nine_term.aic",
        "model.script_path_available",
        "step_null.near_ties",
        "step_null.empty_combined_frame",
        "model.thesis_terms_missing",
    ],
)
def test_python_only_metrics_are_not_compared(name: str) -> None:
    assert metric_tolerance(name) is None


def test_close() -> None:
    assert close(1.0, 1.0, EXACT) and not close(1.0, 1.0 + 1e-15, EXACT)
    assert close(100.0, 100.0 * (1 + 9e-7), FIT) and not close(100.0, 100.0002, FIT)
    assert close(1e-14, 2e-14, P_VALUE)  # the absolute floor
    assert close(math.nan, math.nan, FIT) and not close(math.nan, 0.0, FIT)
    assert close(None, None, FIT) and not close(None, 0.0, FIT)
    # cross-CPU noise of an ill-conditioned fit (seen on CI: ~1e-9 relative, ~1e-15 absolute)
    assert close(-64.01229580064266, -64.01229579743506, DRIFT)
    assert close(3.8705200424601387e-07, 3.870520046901031e-07, DRIFT)
    assert not close(1.0, 1.0 + 5e-8, DRIFT)  # still far tighter than the tests' 1e-6


def test_equal_infinities_are_close_and_opposite_ones_are_not() -> None:
    for tolerance in (EXACT, FIT, DRIFT, P_VALUE):
        assert close(math.inf, math.inf, tolerance) and close(-math.inf, -math.inf, tolerance)
        assert not close(math.inf, -math.inf, tolerance) and not close(math.inf, 1.0, tolerance)


def test_odds_ratios_compare_their_logs() -> None:
    tiny = 1.0055299977864039e-61
    assert close(tiny, tiny * (1 + 1e-10), ODDS_RATIO)
    assert not close(tiny, tiny * 1.001, ODDS_RATIO)
    assert not close(0.0, tiny, ODDS_RATIO)
