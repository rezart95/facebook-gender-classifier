"""The group-tests run on the synthetic deck, written as a results folder."""

from dataclasses import replace
from pathlib import Path

from fbgc_ml.data.analysis import load_synthetic
from fbgc_ml.results.folder import read_results, write_results
from fbgc_ml.stats.group_run import group_run

REPO = Path(__file__).resolve().parents[2]


def test_the_group_run_covers_features_scales_and_chapter_one(tmp_path: Path) -> None:
    data = load_synthetic(REPO / "data" / "synthetic")
    survey = data.catalogue.keys(origin="survey")
    keep = ["msg_contacts_female_share", "msg_chars_mean", "msg_per_contact", *survey[:6]]
    small = replace(data, features=data.features[keep])
    results = group_run(small, "abc", resamples=100)
    assert results.run_id.startswith("2026-group_tests-synthetic-")
    tests = results.tables["group_tests"]
    assert tests["feature_key"].tolist() == keep
    assert set(tests["then_test"]) <= {"student", "welch", "mann_whitney", "skipped"}
    assert len(results.tables["correlations"]) == 6 * 5 // 2
    metrics = set(results.tables["metrics"]["metric"])
    assert {"s1_1.reference_range_low", "s1_1.mean_ci_low", "s1_3.wilcox.w"} <= metrics
    back = read_results(write_results(tmp_path, results))
    assert set(back.tables) == {"group_tests", "correlations", "metrics"}
