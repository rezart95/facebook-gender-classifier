"""The start-up guards on their own: ids, sources, the private destination, trace stages."""

import pandas as pd
import pytest

from fbgc_api.snapshot.errors import SnapshotError
from fbgc_api.snapshot.guards import (
    TRACE_STAGES,
    check_expected_source,
    check_private_destination,
    check_runs_source,
    check_traces,
    detect_source,
)

LOCAL = "postgresql+psycopg://reader:pw@127.0.0.1:5432/fbgc"


def ids(prefix: str, n: int) -> list[str]:
    return [f"{prefix}{i:03d}" for i in range(1, n + 1)]


def test_one_pattern_sets_the_source() -> None:
    assert detect_source(pd.Series(ids("S", 3))) == "synthetic"
    assert detect_source(pd.Series(ids("P", 3))) == "private"


def test_mixed_or_empty_ids_fail_with_counts_only() -> None:
    with pytest.raises(SnapshotError) as caught:
        detect_source(pd.Series([*ids("S", 2), *ids("P", 1), "x9"]))
    assert str(caught.value) == "participant ids are mixed or unknown: 2 S-IDs, 1 P-IDs, 1 other"
    with pytest.raises(SnapshotError, match="no participants"):
        detect_source(pd.Series([], dtype=str))


def test_runs_and_settings_must_agree() -> None:
    with pytest.raises(SnapshotError, match="1 model runs are not synthetic"):
        check_runs_source(pd.DataFrame({"source": ["synthetic", "private"]}), "synthetic")
    with pytest.raises(SnapshotError, match="FBGC_API_DATA_SOURCE is synthetic"):
        check_expected_source("private", "synthetic")


def test_private_data_only_from_a_local_database() -> None:
    check_private_destination(LOCAL, environ={})
    with pytest.raises(SnapshotError, match="local database"):
        check_private_destination("postgresql+psycopg://reader:pw@db.example.org/fbgc", {})
    with pytest.raises(SnapshotError, match="local database"):
        check_private_destination(LOCAL, environ={"PGSERVICE": "elsewhere"})
    with pytest.raises(SnapshotError, match="not valid") as caught:
        check_private_destination("::not a url::", {})
    assert "::not" not in str(caught.value)


GOOD = [{"stage": name} for name in TRACE_STAGES]


def traces(labels: list[object], stages: list[object]) -> pd.DataFrame:
    return pd.DataFrame({"profile_label": labels, "stages": stages})


def test_traces_need_the_recorder_stages() -> None:
    check_traces(traces(["fake-01"], [GOOD]))
    with pytest.raises(SnapshotError, match="2 traces"):
        check_traces(traces(["fake-01"] * 3, [GOOD[:3], "not a list", GOOD]))


def test_traces_must_be_labelled_as_fake_profiles() -> None:
    labels: list[object] = ["fake-02", "real-person", "", None, "Fake-03", "fakeprofile"]
    with pytest.raises(SnapshotError) as caught:
        check_traces(traces(labels, [GOOD] * len(labels)))
    assert str(caught.value) == "5 traces are not labelled as fake profiles"
