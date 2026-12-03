"""Writing results never destroys a good run on a bad write, and run ids never escape the root."""

from pathlib import Path

import pandas as pd
import pytest

from fbgc_ml.results.folder import RunResults, new_run, write_results
from fbgc_ml.results.identity import fingerprint
from fbgc_ml.results.schema import ResultsError, check_run, conform


def a_run() -> dict:
    return new_run(
        era="2019",
        kind="replication",
        model_type="stepwise_logit",
        source="synthetic",
        params={"seed": 50},
        data_hash=fingerprint(pd.DataFrame({"x": [1.0]})),
        seed=50,
        commit="abc",
    )


def tables() -> dict[str, pd.DataFrame]:
    return {
        "metrics": pd.DataFrame(
            {"metric": ["auc"], "repeat": [None], "fold": [None], "value": [0.7]}
        ),
        "thresholds": pd.DataFrame(
            {"threshold": [0.5], "tp": [3], "fp": [5], "tn": [44], "fn": [10]}
        ),
    }


def snapshot(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir())}


def test_a_bad_table_leaves_the_previous_run_untouched(tmp_path: Path) -> None:
    folder = write_results(tmp_path, RunResults(a_run(), tables()))
    before = snapshot(folder)
    bad = {"metrics": tables()["metrics"], "thresholds": pd.DataFrame({"threshold": [0.5]})}
    with pytest.raises(ResultsError, match="missing columns"):
        write_results(tmp_path, RunResults(a_run(), bad))
    assert snapshot(folder) == before
    assert [p.name for p in tmp_path.iterdir()] == [folder.name]


def test_a_bad_table_on_a_first_write_leaves_nothing_behind(tmp_path: Path) -> None:
    bad = {"nonsense": pd.DataFrame({"x": [1]})}
    with pytest.raises(ResultsError, match="unknown results table"):
        write_results(tmp_path, RunResults(a_run(), bad))
    assert list(tmp_path.iterdir()) == []


def test_a_failure_while_writing_leaves_the_previous_run_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = write_results(tmp_path, RunResults(a_run(), tables()))
    before = snapshot(folder)

    def boom(self: pd.DataFrame, *args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", boom)
    with pytest.raises(OSError, match="disk full"):
        write_results(tmp_path, RunResults(a_run(), tables()))
    monkeypatch.undo()
    assert snapshot(folder) == before
    assert [p.name for p in tmp_path.iterdir()] == [folder.name]


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "..",
        ".",
        "/etc",
        "C:/elsewhere",
        "2019-replication-synthetic-af70be2",
        "2019-replication-synthetic-AF70BE22",
        "2019-replication-synthetic-af70be22/../x",
        "2019-replication-synthetic-af70be22\n",
        "2020-replication-synthetic-af70be22",
        "2019-replication-elsewhere-af70be22",
        "2019-Replication-synthetic-af70be22",
    ],
)
def test_a_run_id_that_is_not_a_run_id_is_refused(tmp_path: Path, bad: str) -> None:
    run = a_run()
    run["run_id"] = bad
    with pytest.raises(ResultsError, match="run_id"):
        check_run(run)
    with pytest.raises(ResultsError, match="run_id"):
        write_results(tmp_path, RunResults(run, {}))
    assert list(tmp_path.iterdir()) == []


def test_a_run_id_that_is_not_text_is_refused() -> None:
    run = a_run()
    run["run_id"] = 7
    with pytest.raises(ResultsError, match="run_id"):
        check_run(run)


def test_conform_refuses_an_unknown_table_like_check_table() -> None:
    with pytest.raises(ResultsError, match="unknown results table"):
        conform("nonsense", pd.DataFrame({"x": [1]}))
