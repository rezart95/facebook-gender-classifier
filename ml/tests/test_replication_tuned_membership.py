"""The tuned-threshold report items test whether 0.42 is a winner, not if it is in the range."""

import numpy as np
import pandas as pd

from fbgc_ml.replication.report_items import scoring_rows
from fbgc_ml.replication.report_nine import nine_term_rows
from fbgc_ml.replication.scoring import cut_metrics

# Invented. One M row at 0.415 is right below 0.415, one F row at 0.425 right from 0.425:
# the winners are 0.400-0.414 and 0.425-0.430, a gap holding 0.42.
SPLIT_Y, SPLIT_P = pd.Series([1.0, 0.0]), pd.Series([0.415, 0.425])
# Here the M row at 0.425 is right below 0.425, so the winners are 0.400-0.424.
CONTIGUOUS_Y, CONTIGUOUS_P = pd.Series([1.0, 0.0]), pd.Series([0.425, 0.3])
TUNED = "test-tuned threshold (2019 grid 0.400-0.430)"


def test_split_winners_with_042_in_the_gap_do_not_contain_042() -> None:
    out = cut_metrics("test", SPLIT_Y, SPLIT_P)
    assert (out["test.tuned_2019_low"], out["test.tuned_2019_high"]) == (0.4, 0.43)
    assert out["test.tuned_2019_has_042"] == 0.0


def test_a_contiguous_winner_set_containing_042_does_contain_it() -> None:
    out = cut_metrics("test", CONTIGUOUS_Y, CONTIGUOUS_P)
    assert out["test.tuned_2019_has_042"] == 1.0


def test_nothing_scored_gives_nan_membership() -> None:
    unscored = pd.Series([np.nan, np.nan])
    assert np.isnan(cut_metrics("test", SPLIT_Y, unscored)["test.tuned_2019_has_042"])


def items(y: pd.Series, p: pd.Series) -> list[str]:
    counts = {"test.n_scored": 62.0, "test.n_m_scored": 13.0, "test.n_f_scored": 49.0}
    counts["test.always_f_accuracy"] = 49 / 62
    return scoring_rows({**counts, **cut_metrics("test", y, p)})


def nine_term(y: pd.Series, p: pd.Series) -> list[str]:
    extra = {"nine_term.aic": 1.0, "nine_term.n_used": 5.0}
    return nine_term_rows({**extra, **cut_metrics("nine_term", y, p)})


def test_the_report_item_says_no_for_a_gap_and_yes_for_a_contiguous_set() -> None:
    gap = next(r for r in items(SPLIT_Y, SPLIT_P) if r.startswith(f"| {TUNED}"))
    whole = next(r for r in items(CONTIGUOUS_Y, CONTIGUOUS_P) if r.startswith(f"| {TUNED}"))
    assert gap == f"| {TUNED} | 0.42 | 0.400-0.430 | NO |"
    assert whole == f"| {TUNED} | 0.42 | 0.400-0.424 | yes |"


def test_the_nine_term_row_says_no_for_a_gap_and_yes_for_a_contiguous_set() -> None:
    gap = nine_term(SPLIT_Y, SPLIT_P)[-1]
    whole = nine_term(CONTIGUOUS_Y, CONTIGUOUS_P)[-1]
    assert gap.endswith("| 0.42 | 0.400-0.430 | NO |")
    assert whole.endswith("| 0.42 | 0.400-0.424 | yes |")
