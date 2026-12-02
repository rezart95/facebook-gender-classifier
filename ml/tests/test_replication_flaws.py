"""Flaw measurements: near-separation, the threshold leak, odds ratios, the test balance."""

import numpy as np
import pandas as pd
import pytest

from fbgc_ml.glm.frame import fit_terms
from fbgc_ml.replication.flaws import (
    balance_metrics,
    choose_threshold,
    cv_threshold,
    fold_of,
    odds_ratios,
    separation_metrics,
)


def sample(seed: int = 0, n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"a": rng.normal(size=n), "share": rng.uniform(0.2, 0.9, n)})
    frame["y"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-(frame["a"] - 1)))).astype(float)
    return frame


def test_a_near_separated_fit_shows_huge_estimates_and_extreme_fits() -> None:
    frame = sample()
    frame["sep"] = frame["y"] * 3 + np.random.default_rng(1).uniform(0, 1, len(frame))
    calm = separation_metrics(fit_terms(frame, "y", ["a"]))
    wild = separation_metrics(fit_terms(frame, "y", ["sep"]))
    assert calm["separation.share_fitted_extreme"] == 0.0
    assert wild["separation.share_fitted_extreme"] > 0.9
    assert wild["separation.max_abs_estimate"] > 10 * calm["separation.max_abs_estimate"]
    assert wild["glm.warning_fitted_zero_one"] == 1.0 and wild["glm.converged"] == 0.0


def test_odds_ratios_per_unit_and_per_percentage_point() -> None:
    fit = fit_terms(sample(), "y", ["a", "share"])
    ratios = odds_ratios(fit)
    beta = fit.coefficients[2]
    assert ratios["or.share"] == pytest.approx(np.exp(beta))
    assert ratios["or01.share"] == pytest.approx(np.exp(0.01 * beta))
    assert "or.(Intercept)" not in ratios


def test_folds_are_seeded_and_balanced() -> None:
    folds = fold_of(254)
    assert (folds == fold_of(254)).all()
    assert np.bincount(folds).tolist() == [26, 26, 26, 26, 25, 25, 25, 25, 25, 25]


def test_cv_threshold_uses_only_training_rows_out_of_fold() -> None:
    train = sample(2, 254)
    threshold, oof_accuracy, oof = cv_threshold(train, "y", ["a"])
    assert 0.01 <= threshold <= 0.99
    assert oof.notna().all() and 0.5 < oof_accuracy <= 1.0


def test_choose_threshold_breaks_ties_towards_one_half() -> None:
    y = pd.Series([1.0, 0.0])
    p = pd.Series([0.9, 0.1])
    assert choose_threshold(y, p) == (0.5, 1.0)


@pytest.mark.parametrize("low", [0.42, 0.45])
def test_choose_threshold_equidistant_ties_go_to_the_smaller(low: float) -> None:
    # accuracy is 0.5 for t <= low and for t >= 1 - low, and 0 in between: the two plateaus
    # are symmetric about 0.5, and abs(t - 0.5) differs between them only by float noise
    y = pd.Series([1.0, 0.0])
    p = pd.Series([low + 0.005, 1 - low - 0.005])
    assert choose_threshold(y, p) == (low, 0.5)


def test_balance_counts_the_scored_rows() -> None:
    y = pd.Series([1.0, 0.0, 0.0, 1.0])
    p = pd.Series([0.3, np.nan, 0.2, 0.9])
    assert balance_metrics(y, p) == {
        "test.n": 4.0,
        "test.n_m": 2.0,
        "test.n_scored": 3.0,
        "test.n_m_scored": 2.0,
        "test.n_f_scored": 1.0,
    }
