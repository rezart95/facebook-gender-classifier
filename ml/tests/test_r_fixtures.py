"""The committed R fixtures are complete and come from the pinned R (tools/r_fixtures.sh)."""

import json
from pathlib import Path

R_FIXTURES = Path(__file__).parent / "data" / "r"
GLM_CASES = {
    "infert",
    "mtcars_wt",
    "mtcars_wt_hp",
    "synthetic_10",
    "synthetic_wide",
    "synthetic_near_separated",
    "synthetic_separated",
    "synthetic_collinear",
    "synthetic_constant",
    "synthetic_missing",
    "synthetic_missing_exclude",
    "synthetic_null",
}
STEP_CASES = {
    "infert",
    "synthetic_forward",
    "synthetic_wide",
    "synthetic_collinear",
    "synthetic_missing_unused",
    "synthetic_missing_error",
    "synthetic_start_exclude",
}


def read(name: str) -> dict:
    return json.loads((R_FIXTURES / name).read_text(encoding="utf-8"))


def test_the_fixtures_come_from_r_4_6_2_with_the_default_kinds() -> None:
    session = read("session.json")
    assert session["r_version"].startswith("R version 4.6.2")
    assert session["rng"] == ["Mersenne-Twister", "Inversion", "Rejection"]


def test_every_fixture_file_is_there() -> None:
    assert {p.stem for p in (R_FIXTURES / "glm").glob("*.json")} == GLM_CASES
    assert {p.stem for p in (R_FIXTURES / "step").glob("*.json")} == STEP_CASES
    for name in ("runif.json", "sample.json", "stats.json"):
        assert (R_FIXTURES / name).is_file()


def test_the_2019_split_is_in_the_sample_fixture() -> None:
    cases = read("sample.json")["cases"]
    split = [c for c in cases if c["seed"] == 50 and c["n"] == 324 and c["size"] == 70]
    assert {c["kind"] for c in split} == {"Rejection", "Rounding"}
    for case in split:
        assert len(set(case["values"])) == 70
        assert all(1 <= value <= 324 for value in case["values"])


def test_the_missing_value_cases_pin_both_r_behaviours() -> None:
    error = read("step/synthetic_missing_error.json")
    assert error["error"] == "number of rows in use has changed: remove missing values?"
    unused = read("step/synthetic_missing_unused.json")
    assert unused["error"] is None
    assert "using the 222/254 rows from a combined fit" in unused["warnings"]
