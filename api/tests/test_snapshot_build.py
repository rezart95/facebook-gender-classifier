"""The snapshot built from the seeded database: data, catalogue, runs, traces, fingerprint."""

from pathlib import Path

import numpy as np
import pandas as pd

from fbgc_api.snapshot.fingerprint import fingerprint
from fbgc_api.snapshot.model import Snapshot
from fbgc_api.snapshot.predictions import SnapshotPredictions
from fbgc_ml.data.analysis import load_synthetic

REPO = Path(__file__).resolve().parents[2]


def test_data_matches_the_synthetic_deck(snapshot: Snapshot) -> None:
    deck = load_synthetic(REPO / "data" / "synthetic")
    assert list(snapshot.data.participants["pid"]) == list(deck.participants["pid"])
    present = list(deck.features.columns)
    pd.testing.assert_frame_equal(snapshot.data.features[present], deck.features, check_names=False)
    assert list(snapshot.data.features.columns) == snapshot.data.catalogue.keys()
    assert snapshot.data.label().equals(deck.label())


def test_catalogue_and_counts(snapshot: Snapshot) -> None:
    assert len(snapshot.data.catalogue.features) == len(snapshot.catalogue_rows) == 577
    assert snapshot.counts["participants"] == 367
    assert snapshot.source == "synthetic"
    assert set(snapshot.traces) == {"trace-fake-01"}
    assert isinstance(snapshot.traces["trace-fake-01"]["stages"], list)


def test_runs_hold_their_tables(snapshot: Snapshot, nested_run_id: str) -> None:
    replication = next(r for r in snapshot.runs.values() if r.row["kind"] == "replication")
    assert {"coefficients", "predictions", "stepwise", "thresholds", "metrics"} <= set(
        replication.has()
    )
    assert isinstance(replication.row["params"], dict)
    group = next(r for r in snapshot.runs.values() if r.row["kind"] == "group_tests")
    assert group.row["cv_scheme"] is None  # NULL text stays None, not NaN
    nested = snapshot.runs[nested_run_id]
    assert {"calibration", "importance", "permutation"} <= set(nested.has())
    assert str(nested.tables["predictions"]["fold"].dtype) == "Int64"


def test_the_adapter_reads_every_repeat(snapshot: Snapshot, nested_run_id: str) -> None:
    source = SnapshotPredictions(snapshot.runs)
    nested = source.predictions(nested_run_id)
    assert sorted(nested["repeat"].unique()) == [0, 1]
    assert not nested.duplicated(["pid", "repeat"]).any()
    assert source.evaluation(nested_run_id) == "out_of_fold"
    replication = next(r for r in snapshot.runs if r.startswith("2026-replication"))
    assert source.evaluation(replication) == "holdout"
    assert set(source.predictions(replication)["repeat"]) == {0}
    assert source.predictions("no-such-run").empty
    assert nested_run_id in source.runs_with_predictions()


def test_fingerprint_is_stable_and_sensitive() -> None:
    frames = {"t": pd.DataFrame({"a": [2.0, 1.0], "b": ["x", None]})}
    shuffled = {"t": frames["t"].iloc[::-1]}
    assert fingerprint(frames) == fingerprint(shuffled)
    changed = {"t": pd.DataFrame({"a": [2.0, np.nextafter(1.0, 2)], "b": ["x", None]})}
    assert fingerprint(frames) != fingerprint(changed)
