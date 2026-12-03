"""Results folders: deterministic run ids, a lossless round trip, refused shapes."""

import json
from pathlib import Path

import pandas as pd
import pytest

from fbgc_ml.results.folder import RunResults, new_run, read_results, run_folders, write_results
from fbgc_ml.results.identity import fingerprint, run_id
from fbgc_ml.results.schema import ResultsError


def a_run(params: dict | None = None) -> dict:
    data_hash = fingerprint(pd.DataFrame({"x": [1.0, 2.5]}))
    return new_run(
        era="2019",
        kind="replication",
        model_type="stepwise_logit",
        source="synthetic",
        params=params or {"seed": 50},
        data_hash=data_hash,
        seed=50,
        commit="abc",
    )


def tables() -> dict[str, pd.DataFrame]:
    return {
        "metrics": pd.DataFrame(
            {
                "metric": ["accuracy", "auc"],
                "repeat": [None, 0],
                "fold": [None, 1],
                "value": [0.8, 0.7],
            }
        ),
        "coefficients": pd.DataFrame(
            {
                "feature_key": ["(Intercept)"],
                "estimate": [1.5],
                "std_error": [0.5],
                "stat": [3.0],
                "p_value": [0.0027],
            }
        ),
        "stepwise": pd.DataFrame(
            {
                "step": [0, 1],
                "action": ["start", "+"],
                "feature_key": [None, "a"],
                "aic": [250.0, 240.0],
            }
        ),
        "thresholds": pd.DataFrame(
            {"threshold": [0.5], "tp": [3], "fp": [5], "tn": [44], "fn": [10]}
        ),
        "predictions": pd.DataFrame(
            {"pid": ["S001"], "repeat": [0], "fold": [None], "probability": [0.2]}
        ),
    }


def test_run_ids_are_deterministic_and_readable() -> None:
    first, second = a_run()["run_id"], a_run()["run_id"]
    assert first == second
    assert first.startswith("2019-replication-synthetic-") and len(first.split("-")[-1]) == 8
    assert a_run({"seed": 51})["run_id"] != first
    assert run_id("2026", "group_tests", "private", {}, "x") != run_id(
        "2026", "group_tests", "private", {}, "y"
    )


def test_a_round_trip_keeps_every_table(tmp_path: Path) -> None:
    folder = write_results(tmp_path, RunResults(a_run(), tables()))
    back = read_results(folder)
    assert back.run_id == folder.name
    assert set(back.tables) == set(tables())
    assert back.tables["metrics"]["fold"].tolist()[1] == 1
    assert pd.isna(back.tables["metrics"]["fold"].tolist()[0])
    assert pd.isna(back.tables["stepwise"]["feature_key"].iloc[0])
    assert json.loads((folder / "run.json").read_text(encoding="utf-8"))["seed"] == 50


def test_a_rerun_replaces_the_folder(tmp_path: Path) -> None:
    write_results(tmp_path, RunResults(a_run(), tables()))
    folder = write_results(tmp_path, RunResults(a_run(), {"metrics": tables()["metrics"]}))
    assert sorted(p.name for p in folder.iterdir()) == ["metrics.parquet", "run.json"]


def test_a_missing_column_or_a_wrong_dtype_is_refused(tmp_path: Path) -> None:
    bad = {"metrics": pd.DataFrame({"metric": ["a"], "value": [1.0]})}
    with pytest.raises(ResultsError, match="missing columns"):
        write_results(tmp_path, RunResults(a_run(), bad))
    folder = write_results(tmp_path, RunResults(a_run(), tables()))
    pd.DataFrame({"threshold": ["x"], "tp": [1], "fp": [1], "tn": [1], "fn": [1]}).to_parquet(
        folder / "thresholds.parquet", index=False
    )
    with pytest.raises(ResultsError, match="thresholds.threshold"):
        read_results(folder)


def test_an_incomplete_run_json_is_refused(tmp_path: Path) -> None:
    run = a_run()
    del run["source"]
    with pytest.raises(ResultsError, match="source"):
        write_results(tmp_path, RunResults(run, {}))


def test_run_folders_finds_one_run_or_all_runs(tmp_path: Path) -> None:
    folder = write_results(tmp_path, RunResults(a_run(), {}))
    other = write_results(tmp_path, RunResults(a_run({"seed": 7}), {}))
    assert run_folders(folder) == [folder]
    assert run_folders(tmp_path) == sorted([folder, other])
