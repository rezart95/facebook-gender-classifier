"""The three replication runs and the report, on the fake 2019 bundle and synthetic data."""

from dataclasses import replace
from pathlib import Path

import pandas as pd

from fbgc_ml.data.analysis import AnalysisData, load_synthetic
from fbgc_ml.data.legacy_2019 import load_legacy_2019
from fbgc_ml.data.pid_map import pids_by_code
from fbgc_ml.replication.report import render_report
from fbgc_ml.replication.runs import kind_check, legacy_run
from fbgc_ml.replication.runs_2026 import faithful_run, synthetic_run
from fbgc_ml.results.folder import read_results, write_results
from fbgc_ml.rsample.sample import SampleKind

REPO = Path(__file__).resolve().parents[2]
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
    assert "rows without a P-ID: 1" in text
    assert "QZ" not in text and "P0" not in text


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
