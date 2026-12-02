"""tools/r_fixture_drift.py: committed R fixtures against a fresh run, on small fake trees."""

import json
from pathlib import Path

from r_fixture_drift import differences, drift, main

FIXTURE = {"case": "infert", "aic": 257.79, "coefficients": [1.5, -0.25], "error": None}


def tree(root: Path, files: dict[str, object]) -> Path:
    for name, payload in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
    return root


def test_identical_trees_do_not_drift(tmp_path: Path) -> None:
    old = tree(tmp_path / "old", {"glm/infert.json": FIXTURE, "session.json": {"r": "4.6.2"}})
    new = tree(tmp_path / "new", {"glm/infert.json": FIXTURE, "session.json": {"r": "4.6.2"}})
    assert drift(new, old) == []
    assert main([str(new), str(old)]) == 0


def test_last_digit_noise_passes_and_a_real_change_fails() -> None:
    noisy = {**FIXTURE, "aic": 257.79 * (1 + 3e-15)}
    assert differences(noisy, FIXTURE) == []
    changed = {**FIXTURE, "coefficients": [1.5, -0.2500001]}
    assert differences(changed, FIXTURE) == ["coefficients[1]: -0.25 -> -0.2500001"]


def test_structure_and_strings_must_match() -> None:
    assert differences({**FIXTURE, "case": "mtcars"}, FIXTURE) == ["case: 'infert' -> 'mtcars'"]
    assert differences({**FIXTURE, "coefficients": [1.5]}, FIXTURE) == [
        "coefficients: length 2 -> 1"
    ]
    extra = {**FIXTURE, "warnings": []}
    assert differences(extra, FIXTURE) == ["<root>: keys ['warnings'] added or removed"]
    assert differences({**FIXTURE, "error": 0}, FIXTURE) == ["error: None -> 0"]
    assert differences(True, 1) == ["<root>: 1 -> True"]


def test_missing_and_extra_files_are_named(tmp_path: Path) -> None:
    old = tree(tmp_path / "old", {"glm/infert.json": FIXTURE, "stats.json": {}})
    new = tree(tmp_path / "new", {"glm/infert.json": FIXTURE, "step/new_case.json": {}})
    assert drift(new, old) == [
        "stats.json: missing from the new run",
        "step/new_case.json: not committed",
    ]
    assert main([str(new), str(old)]) == 1


def test_many_differences_in_one_file_are_summarised(tmp_path: Path) -> None:
    old = tree(tmp_path / "old", {"runif.json": {"draws": [0.1] * 8}})
    new = tree(tmp_path / "new", {"runif.json": {"draws": [0.2] * 8}})
    problems = drift(new, old)
    assert len(problems) == 6
    assert problems[-1] == "runif.json: and 3 more differences"


def test_the_committed_fixtures_agree_with_themselves() -> None:
    committed = Path(__file__).resolve().parents[2] / "ml" / "tests" / "data" / "r"
    assert drift(committed, committed) == []
