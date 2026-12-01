"""The three replication runs and the report, on the fake 2019 bundle and synthetic data."""

import re
from dataclasses import replace
from pathlib import Path

import pandas as pd

from fbgc_ml.data.analysis import AnalysisData, load_synthetic
from fbgc_ml.data.legacy_2019 import load_legacy_2019
from fbgc_ml.data.pid_map import pids_by_code
from fbgc_ml.replication.report import render_report
from fbgc_ml.replication.runs import kind_check, legacy_run, to_2026
from fbgc_ml.replication.runs_2026 import faithful_run, synthetic_run
from fbgc_ml.replication.thesis import THESIS_TERMS
from fbgc_ml.results.folder import read_results, write_results
from fbgc_ml.rsample.sample import SampleKind

REPO = Path(__file__).resolve().parents[2]
HEADINGS = ("- rejection:", "not in the 2019 order", "## Missing values")
SECRET = "test-secret-" + "x" * 40


def fake_private_data(merged) -> tuple[AnalysisData, dict[str, str]]:
    """Anonymized-looking data for the fake people: 2026 keys, P-IDs from the test secret."""
    catalogue = load_synthetic(REPO / "data" / "synthetic").catalogue
    profiles = pd.DataFrame(
        {"folder_code": merged.codes, "wave": 1, "status": "ok", "gender": "F"}
    ).iloc[1:]  # the first 2019 person has no export, so no P-ID
    pid_map, ambiguous = pids_by_code(profiles, SECRET)
    assert ambiguous == 0
    legacy_to_key = catalogue.legacy_to_key()
    columns = {legacy_to_key[c]: c for c in merged.table.columns if c in legacy_to_key}
    features = merged.table[list(columns.values())].rename(
        columns={v: k for k, v in columns.items()}
    )
    pids = merged.codes.map(pid_map)
    features = features[pids.notna().to_numpy()].set_index(pd.Index(pids.dropna(), name="pid"))
    gender = merged.label[pids.notna().to_numpy()].map({1.0: "M", 0.0: "F"}).to_numpy()
    people = pd.DataFrame({"pid": features.index, "gender": gender}).sort_values("pid")
    data = AnalysisData(
        people.reset_index(drop=True), features.sort_index().copy(), catalogue, "private"
    )
    return data, pid_map


def test_the_legacy_run_writes_a_complete_results_folder(legacy_bundle, tmp_path: Path) -> None:
    merged = load_legacy_2019(legacy_bundle.features, legacy_bundle.scales, legacy_bundle.info)
    run = legacy_run(merged, SampleKind.ROUNDING, "abc")
    assert run.results.run_id.startswith("2019-replication-private-")
    assert set(run.results.tables) == {"metrics", "stepwise", "coefficients", "thresholds"}
    metrics = set(run.results.tables["metrics"]["metric"])
    assert {"s1_1.student.t", "s1_3.wilcox.w", "step_null.start_aic", "cv.threshold"} <= metrics
    back = read_results(write_results(tmp_path, run.results))
    assert back.run["params"]["sample_kind"] == "rounding"


def test_the_report_compares_every_item_and_names_no_code(legacy_bundle) -> None:
    merged = load_legacy_2019(legacy_bundle.features, legacy_bundle.scales, legacy_bundle.info)
    run = legacy_run(merged, SampleKind.REJECTION, "abc")
    checks = {str(kind): kind_check(merged, kind) for kind in SampleKind}
    data, pid_map = fake_private_data(merged)
    faithful = faithful_run(data, merged, pid_map, SampleKind.REJECTION, "abc")
    text = render_report(run, checks, {"rows": 324}, faithful)
    assert "items reproduced" in text and "| null AIC | 248.2455 |" in text
    assert "- rejection:" in text and "- rounding:" in text
    kind, order, missing = (text.index(h) for h in HEADINGS)  # diagnosis order
    assert kind < order < missing
    assert "rows without a P-ID: 1" in text
    assert "QZ" not in text and re.search(r"\bP\d{3}\b", text) is None


def test_the_faithful_run_writes_the_split_per_pid(legacy_bundle) -> None:
    merged = load_legacy_2019(legacy_bundle.features, legacy_bundle.scales, legacy_bundle.info)
    data, pid_map = fake_private_data(merged)
    run = faithful_run(data, merged, pid_map, SampleKind.REJECTION, "abc")
    assert run.results.run_id.startswith("2026-replication-private-")
    split = run.results.tables["split_2019"]
    assert len(split) == 323 and set(split["split"]) == {"train", "test"}
    assert split["pid"].str.fullmatch(r"P\d{3}").all()
    predictions = run.results.tables["predictions"]
    assert set(predictions["pid"]) <= set(split.loc[split["split"] == "test", "pid"])
    coefficients = run.results.tables["coefficients"]["feature_key"].tolist()
    assert coefficients[:2] == ["(Intercept)", "msg_contacts_female_share"]


def test_the_synthetic_run_uses_s_ids_and_its_own_split() -> None:
    data = load_synthetic(REPO / "data" / "synthetic")
    keep = list(data.features.columns[:40]) + ["msg_contacts_female_share", "msg_hour_04"]
    small = replace(data, features=data.features[list(dict.fromkeys(keep))])
    run = synthetic_run(small, "abc")
    assert run.results.run_id.startswith("2026-replication-synthetic-")
    assert run.results.tables["split_2019"]["pid"].str.startswith("S").all()
    assert (run.results.tables["split_2019"]["split"] == "test").sum() == 70


def test_the_faithful_run_leaves_out_rows_whose_2019_code_is_not_unique(legacy_bundle) -> None:
    merged = load_legacy_2019(legacy_bundle.features, legacy_bundle.scales, legacy_bundle.info)
    data, pid_map = fake_private_data(merged)
    codes = merged.codes.copy()
    codes.iloc[10] = codes.iloc[9]  # two 2019 rows with one code after normalisation
    clash = replace(merged, codes=codes)
    run = faithful_run(data, clash, pid_map, SampleKind.REJECTION, "abc")
    assert run.outcome.metrics["faithful.duplicate_codes"] == 2
    assert run.outcome.metrics["data.rows_without_pid"] == 3  # the missing export and the pair
    split = run.results.tables["split_2019"]
    assert len(split) == 321 and split["pid"].is_unique
    text = render_report(legacy_run(merged, SampleKind.REJECTION, "abc"), {}, {}, run)
    assert "rows without a P-ID: 3 (2 of them share a 2019 code)" in text
    assert pid_map[codes.iloc[9]] not in text and codes.iloc[9] not in text


def test_to_2026_keeps_a_place_for_a_term_without_a_2026_key() -> None:
    data = load_synthetic(REPO / "data" / "synthetic")
    keys = to_2026(("msg_MFprops.femmine", "no_such_2019_column"), data)
    assert keys[0] == "msg_contacts_female_share" and len(keys) == 2
    assert keys[1] not in data.features.columns


def test_the_report_says_which_thesis_terms_and_script_terms_were_lost(legacy_bundle) -> None:
    merged = load_legacy_2019(legacy_bundle.features, legacy_bundle.scales, legacy_bundle.info)
    data, pid_map = fake_private_data(merged)
    full = faithful_run(data, merged, pid_map, SampleKind.REJECTION, "abc")
    assert full.outcome.metrics["model.script_path_available"] == 1.0
    assert "terms missing" not in render_report(
        legacy_run(merged, SampleKind.REJECTION, "x"), {}, {}, full
    )
    lost = THESIS_TERMS[0]
    thin = replace(data, features=data.features.drop(columns=["msg_contacts_female_share"]))
    faithful = faithful_run(thin, merged, pid_map, SampleKind.REJECTION, "abc")
    legacy = legacy_run(
        replace(merged, table=merged.table.drop(columns=[lost])), SampleKind.ROUNDING, "x"
    )
    checks = {
        "rounding": kind_check(
            replace(merged, table=merged.table.drop(columns=[lost])), SampleKind.ROUNDING
        )
    }
    assert checks["rounding"]["thesis_terms_missing"] == 1
    text = render_report(legacy, checks, {}, faithful)
    expected = f"thesis terms missing: 1 of 8: {lost}"
    assert text.count(expected) == 2  # the 2019 rerun and the faithful rerun
    assert text.count("script path skipped: 1 of 5 start terms unavailable") == 2
