"""The thesis tests, p.adjust and Spearman correlations against R 4.6.2; effect sizes."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fbgc_ml.stats.adjust import benjamini_hochberg, holm
from fbgc_ml.stats.correlations import spearman_pairs
from fbgc_ml.stats.effects import bootstrap_intervals, hedges_g, rank_biserial
from fbgc_ml.stats.rtests import shapiro_test, t_test, var_test, wilcox_test

STATS = json.loads((Path(__file__).parent / "data/r/stats.json").read_text(encoding="utf-8"))
RTOL = 1e-6


def close(result, expected: dict, rtol: float = RTOL) -> None:
    assert result.statistic == pytest.approx(expected["statistic"], rel=rtol)
    assert result.p_value == pytest.approx(expected["p_value"], rel=1e-4, abs=1e-12)
    if result.parameter:
        np.testing.assert_allclose(result.parameter, expected["parameter"], rtol=rtol)


@pytest.mark.parametrize("name", ["share", "chars", "per_contact_log"])
def test_the_thesis_tests_match_r(name: str) -> None:
    case = STATS[name]
    m, f = np.array(case["m"]), np.array(case["f"])
    close(shapiro_test(m), case["shapiro_m"], rtol=1e-5)
    close(shapiro_test(f), case["shapiro_f"], rtol=1e-5)
    close(shapiro_test(np.concatenate([m, f])), case["shapiro_all"], rtol=1e-5)
    close(var_test(m, f), case["var_test"])
    close(t_test(m, f, equal_var=True), case["student"])
    close(t_test(m, f, equal_var=False), case["welch"])
    close(wilcox_test(m, f), case["wilcox"])


def test_the_exact_wilcoxon_case_matches_r() -> None:
    case = STATS["wilcox_exact"]
    close(wilcox_test(np.array(case["m"]), np.array(case["f"])), case)


def test_shapiro_refuses_what_r_refuses() -> None:
    assert shapiro_test(np.array([1.0, 2.0])) is None
    assert shapiro_test(np.array([3.0, 3.0, 3.0, 3.0])) is None


def test_holm_and_bh_match_p_adjust() -> None:
    p = np.array(STATS["p_adjust"]["p"])
    np.testing.assert_allclose(holm(p), STATS["p_adjust"]["holm"], rtol=1e-12)
    np.testing.assert_allclose(benjamini_hochberg(p), STATS["p_adjust"]["bh"], rtol=1e-12)
    with_gap = np.array([0.01, np.nan, 0.04])
    np.testing.assert_allclose(holm(with_gap), [0.02, np.nan, 0.04])


def test_spearman_pairs_match_r_pairwise_complete() -> None:
    case = STATS["spearman"]
    frame = pd.DataFrame({k: np.array(v, dtype=float) for k, v in case["data"].items()})
    pairs = spearman_pairs(frame[case["columns"]])
    k = len(case["columns"])
    rho = np.array(case["rho"]).reshape(k, k, order="F")
    n = np.array(case["n"]).reshape(k, k, order="F")
    for row in pairs.itertuples():
        i, j = case["columns"].index(row.a), case["columns"].index(row.b)
        assert row.rho == pytest.approx(rho[i, j], rel=1e-10)
        assert row.n == n[i, j]
    assert len(pairs) == k * (k - 1) // 2


def test_effect_sizes_have_the_m_minus_f_sign() -> None:
    m, f = np.array([5.0, 6.0, 7.0, 8.0]), np.array([1.0, 2.0, 3.0, 4.0, 2.5])
    assert hedges_g(m, f) > 0
    assert rank_biserial(m, f) == 1.0
    assert rank_biserial(f, m) == -1.0


def test_bootstrap_intervals_are_seeded_per_feature() -> None:
    rng = np.random.default_rng(1)
    m, f = rng.normal(0.5, 1, 40), rng.normal(0, 1, 160)
    first = bootstrap_intervals(m, f, "msg_count")
    assert first == bootstrap_intervals(m, f, "msg_count")
    assert first != bootstrap_intervals(m, f, "wall_likes")
    assert first["g_lo"] < first["g"] < first["g_hi"]
    assert first["rb_lo"] < first["rb"] < first["rb_hi"]
