"""The group-run record: identity, sensitivity, and content against independent computations."""

import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from fbgc_ml.data.analysis import AnalysisData, load_synthetic
from fbgc_ml.results.folder import RunResults, read_results, write_results
from fbgc_ml.stats.group_run import group_run

REPO = Path(__file__).resolve().parents[2]
HAND = ["msg_contacts_female_share", "msg_chars_mean", "msg_per_contact"]


@pytest.fixture(scope="module")
def small() -> AnalysisData:
    data = load_synthetic(REPO / "data" / "synthetic")
    keep = [*HAND, *data.catalogue.keys(origin="survey")[:6]]
    return replace(data, features=data.features[keep])


@pytest.fixture(scope="module")
def results(small: AnalysisData) -> RunResults:
    return group_run(small, "abc", resamples=50)


def groups(data: AnalysisData, key: str) -> tuple[np.ndarray, np.ndarray]:
    label, values = data.label(), data.features[key]
    ok = values.notna() & label.notna()
    return values[ok & (label == 1.0)].to_numpy(), values[ok & (label == 0.0)].to_numpy()


def test_the_same_data_gives_the_same_run_and_tables(small: AnalysisData, results: RunResults):
    again = group_run(small, "abc", resamples=50)
    assert again.run_id == results.run_id
    assert set(again.tables) == set(results.tables)
    for name, table in results.tables.items():
        pd.testing.assert_frame_equal(again.tables[name], table)


def test_the_run_id_ignores_the_commit_but_not_resamples_or_data(
    small: AnalysisData, results: RunResults
):
    assert group_run(small, "def", resamples=50).run_id == results.run_id
    assert group_run(small, "abc", resamples=60).run_id != results.run_id
    label, features = small.label(), small.features.copy()
    first = features.index[label.notna().to_numpy()][0]
    features.loc[first, "msg_chars_mean"] += 1.0
    changed = group_run(replace(small, features=features), "abc", resamples=50)
    assert changed.run_id != results.run_id


def test_the_run_record_names_its_source(small: AnalysisData, results: RunResults, tmp_path: Path):
    assert results.run["source"] == small.source == "synthetic"
    assert re.fullmatch(r"2026-group_tests-synthetic-[0-9a-f]{8}", results.run_id)
    folder = write_results(tmp_path, results)
    written = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    assert written["source"] == "synthetic"
    assert written["run_id"] == results.run_id


def test_tested_features_match_scipy_mann_whitney(small: AnalysisData, results: RunResults):
    tests = results.tables["group_tests"].set_index("feature_key")
    assert (tests["then_test"] != "skipped").any()
    for key in tests.index[tests["then_test"] != "skipped"]:
        m, f = groups(small, key)
        assert tests.loc[key, "n_m"] == len(m)
        assert tests.loc[key, "n_f"] == len(f)
        expected = stats.mannwhitneyu(m, f, alternative="two-sided", method="asymptotic")
        assert tests.loc[key, "p_mw"] == pytest.approx(expected.pvalue, abs=1e-12)


def test_correlation_rows_match_scipy_spearman(small: AnalysisData, results: RunResults):
    label = small.label()
    labelled = small.features.loc[label.notna().to_numpy()]
    table = results.tables["correlations"]
    assert len(table) == 15
    for row in table.itertuples():
        pair = labelled[[row.a, row.b]].dropna()
        expected = stats.spearmanr(pair[row.a], pair[row.b])
        assert row.n == len(pair)
        assert row.rho == pytest.approx(float(expected.statistic), abs=1e-12)


def test_chapter_one_metrics_match_independent_computation(
    small: AnalysisData, results: RunResults
):
    metrics = results.tables["metrics"].set_index("metric")["value"]
    label = small.label()
    share = small.features.loc[label.notna().to_numpy(), "msg_contacts_female_share"].dropna()
    z = 1.959963984540054  # the 97.5% normal quantile
    assert metrics["s1_1.n"] == len(share)
    assert metrics["s1_1.mean"] == pytest.approx(share.mean(), abs=1e-12)
    low = share.mean() - z * share.std(ddof=1)
    assert metrics["s1_1.reference_range_low"] == pytest.approx(low, abs=1e-12)
    m, f = groups(small, "msg_per_contact")
    expected_w = stats.mannwhitneyu(np.log(m), np.log(f), method="asymptotic").statistic
    assert metrics["s1_3.wilcox.w"] == pytest.approx(float(expected_w), abs=1e-9)


def test_the_round_trip_returns_equal_tables(results: RunResults, tmp_path: Path):
    back = read_results(write_results(tmp_path, results))
    assert back.run == results.run
    assert set(back.tables) == set(results.tables)
    for name, table in results.tables.items():
        pd.testing.assert_frame_equal(back.tables[name], table, check_dtype=False)
