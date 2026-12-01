"""step()'s ordering rules: zero-df drops come first, ties keep table order, NaN goes last."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fbgc_ml.stepwise.step import choose_move, stepwise
from fbgc_ml.stepwise.tables import Candidate

COLLINEAR = Path(__file__).parent / "data" / "r" / "step" / "synthetic_collinear.json"
NAN = float("nan")


def test_zero_df_drops_come_before_any_add_like_r() -> None:
    # R 4.6.2 (rocker/r-ver:4.6.2), run on the data of the synthetic_collinear fixture:
    #   step(glm(y ~ msg_n_contacts + msg_count + collinear_sum + constant, binomial),
    #        scope = <the fixture's scope formula>, direction = "both", trace = 0)$anova
    #   Step               Df Deviance Resid.Df Resid.Dev  AIC
    #                      NA NA       251      250.7935   256.7935
    #   - constant          0  0.000    251      250.7935   256.7935
    #   - collinear_sum     0  0.000    251      250.7935   256.7935
    #   - msg_n_contacts    1  1.010    252      251.8037   255.8037
    #   + msg_contact_gini -1  2.287    251      249.5169   255.5169
    #   + msg_chars_total  -1  2.027    250      247.4902   255.4902
    #   + collinear_sum    -1  2.483    249      245.0076   255.0076
    # final terms msg_count + msg_contact_gini + msg_chars_total + collinear_sum, AIC
    # 255.0075809025, and no warning. The last move is an exact tie in theory (collinear_sum is
    # msg_n_contacts + msg_count): the two add1 AICs differ by 1 ulp and R's noise ranks
    # collinear_sum first, ours msg_n_contacts. Both models are the same fit.
    r_aics = [256.7935421852, 256.7935421852, 256.7935421852, 255.8036647867, 255.5169161453]
    r_aics += [255.4901927492, 255.0075809025]
    case = json.loads(COLLINEAR.read_text(encoding="utf-8"))
    frame = pd.DataFrame({k: np.array(v, dtype=float) for k, v in case["data"].items()})
    start = ["msg_n_contacts", "msg_count", "collinear_sum", "constant"]
    result = stepwise(frame, "y", case["scope"], start=start)
    moves = [f"{r.action} {r.feature_key}" for r in result.trace[1:]]
    assert moves[:5] == [
        "- constant",
        "- collinear_sum",
        "- msg_n_contacts",
        "+ msg_contact_gini",
        "+ msg_chars_total",
    ]
    assert moves[5] in ("+ collinear_sum", "+ msg_n_contacts")
    assert [r.aic for r in result.trace] == pytest.approx(r_aics, rel=1e-6)
    assert sorted(result.model.terms[:3]) == ["msg_chars_total", "msg_contact_gini", "msg_count"]
    assert result.model.fit.aic == pytest.approx(255.0075809025, rel=1e-6)
    # Both exact ties are genuine (double_third = 2 * msg_chars_total, collinear_sum is the sum
    # of two columns): R had no warning, the port now says where the choice was noise.
    assert result.stopped == "best"
    assert [w[:18] for w in result.warnings] == ["near tie at step 5", "near tie at step 6"]
    assert "+ msg_chars_total and + double_third differ by 0.0e+00" in result.warnings[0]


def test_ties_keep_table_order() -> None:
    none = Candidate("none", None, NAN, 10.0, 12.0)
    first = Candidate("+", "a", 1.0, 8.0, 11.0)
    second = Candidate("+", "b", 1.0, 8.0, 11.0)
    assert choose_move([none, second, first]) == second
    assert choose_move([none, first, second]) == first


def test_nan_aic_goes_last() -> None:
    none = Candidate("none", None, NAN, 10.0, 12.0)
    broken = Candidate("+", "c", 1.0, NAN, NAN)
    add = Candidate("+", "a", 1.0, 8.0, 11.0)
    assert choose_move([none, broken, add]) == add
    unknown = Candidate("none", None, NAN, NAN, NAN)  # a <none> row whose AIC is NaN
    assert choose_move([unknown, add]) == add


def test_a_drop_tied_with_none_stops() -> None:
    none = Candidate("none", None, NAN, 10.0, 12.0)
    assert choose_move([none, Candidate("-", "a", 1.0, 10.0, 12.0)]) is None
    assert choose_move([none, Candidate("+", "z", 0.0, 1.0, 1.0)]) is None
