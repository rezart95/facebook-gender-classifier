"""The glm.fit port against R 4.6.2: every fixture fit, to 1e-6 relative."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fbgc_ml.glm.frame import fit_terms
from fbgc_ml.glm.summary import coefficient_table

R_GLM = Path(__file__).parent / "data" / "r" / "glm"
CASES = sorted(path.stem for path in R_GLM.glob("*.json"))
RTOL = 1e-6


def fixture(name: str) -> dict:
    return json.loads((R_GLM / f"{name}.json").read_text(encoding="utf-8"))


def frame_of(case: dict) -> pd.DataFrame:
    return pd.DataFrame({k: np.array(v, dtype=float) for k, v in case["data"].items()})


def by_name(values: dict) -> dict[str, float]:
    return {name: np.nan if value is None else value for name, value in values.items()}


@pytest.mark.parametrize("name", CASES)
def test_fit_matches_r(name: str) -> None:
    case = fixture(name)
    fit = fit_terms(frame_of(case), case["response"], case["terms"])
    table = coefficient_table(fit).set_index("feature_key")
    assert fit.rank == case["rank"]
    assert fit.n == case["n_used"]
    assert fit.iterations == case["iterations"]
    assert fit.converged == case["converged"]
    assert fit.boundary == case["boundary"]
    assert fit.aliased == case["aliased"]
    assert sorted(fit.warnings) == sorted(case["warnings"])
    for column, key in (("estimate", "coefficients"), ("std_error", "std_errors")):
        expected = by_name(case[key])
        got = table.loc[list(expected), column].to_numpy()
        np.testing.assert_allclose(got, list(expected.values()), rtol=RTOL, err_msg=column)
    for key in ("deviance", "null_deviance", "aic"):
        assert getattr(fit, key) == pytest.approx(case[key], rel=RTOL, abs=1e-9), key
    fitted = np.array([np.nan if v is None else v for v in case["fitted"]])
    np.testing.assert_allclose(fit.fitted, fitted[~np.isnan(fitted)], rtol=RTOL, atol=1e-12)


@pytest.mark.parametrize("name", ["infert", "synthetic_10", "mtcars_wt_hp"])
def test_z_and_p_values_match_r(name: str) -> None:
    case = fixture(name)
    table = coefficient_table(fit_terms(frame_of(case), case["response"], case["terms"]))
    table = table.set_index("feature_key")
    np.testing.assert_allclose(table["stat"], list(case["z_values"].values()), rtol=RTOL)
    np.testing.assert_allclose(table["p_value"], list(case["p_values"].values()), rtol=1e-5)


@settings(max_examples=25, deadline=None)
@given(st.integers(min_value=0, max_value=10_000), st.integers(min_value=1, max_value=4))
def test_aic_is_deviance_plus_twice_the_rank(seed: int, p: int) -> None:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(60, p)), columns=[f"x{i}" for i in range(p)])
    frame["y"] = (rng.uniform(size=60) < 0.3).astype(float)
    if frame["y"].nunique() < 2:
        frame.loc[0, "y"] = 1.0 - frame.loc[0, "y"]
    fit = fit_terms(frame, "y", [f"x{i}" for i in range(p)])
    assert fit.aic == pytest.approx(fit.deviance + 2 * fit.rank, rel=1e-9)
