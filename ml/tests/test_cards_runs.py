"""Runs of record: selectors on run.json fields, exactly one folder per alias, summary metrics."""

import json
from pathlib import Path

import pandas as pd
import pytest

from fbgc_ml.cards.placeholders import CardError
from fbgc_ml.cards.runs import load_runs, run_selectors, select, unavailable_aliases
from fbgc_ml.cards.sources_2026 import ALIASES_2026
from fbgc_ml.results.summary import run_records, summary_metrics


def folder(root: Path, run_id: str, record: dict, metrics: pd.DataFrame) -> Path:
    path = root / run_id
    path.mkdir(parents=True)
    (path / "run.json").write_text(json.dumps({"run_id": run_id, **record}), encoding="utf-8")
    metrics.to_parquet(path / "metrics.parquet", index=False)
    return path


def metrics(rows: list[tuple[str, object, object, float]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["metric", "repeat", "fold", "value"])
    return frame.astype({"repeat": "Int64", "fold": "Int64"})


def test_selectors_match_dotted_params(tmp_path: Path) -> None:
    folder(
        tmp_path,
        "2026-nested_cv-synthetic-00000001",
        {"kind": "nested_cv", "params": {"model": "lightgbm"}},
        metrics([]),
    )
    folder(
        tmp_path,
        "2026-nested_cv-synthetic-00000002",
        {"kind": "nested_cv", "params": {"model": "logit_enet"}},
        metrics([]),
    )
    records = run_records(tmp_path)
    chosen = select(records, "x", {"kind": "nested_cv", "params.model": "lightgbm"}, "synthetic")
    assert chosen is not None and chosen[1]["run_id"].endswith("00000001")
    with pytest.raises(CardError, match="2 results folders match"):
        select(records, "x", {"kind": "nested_cv"}, "synthetic")


def test_a_missing_run_is_an_error_unless_a_synthetic_2b_run(tmp_path: Path) -> None:
    assert select([], "cv_lightgbm_all", {"kind": "nested_cv"}, "synthetic") is None
    with pytest.raises(CardError, match="replication_2026: no results folder"):
        select([], "replication_2026", {"kind": "replication"}, "synthetic")
    with pytest.raises(CardError, match="cv_lightgbm_all: no results folder"):
        select([], "cv_lightgbm_all", {"kind": "nested_cv"}, "private")
    with pytest.raises(CardError, match="replication_2019: no results folder"):
        load_runs("private", tmp_path)


def test_an_unknown_source_and_duplicate_metrics_are_card_errors(tmp_path: Path) -> None:
    with pytest.raises(CardError, match="no runs of record for source 'web'"):
        load_runs("web", tmp_path)
    path = folder(
        tmp_path,
        "2026-nested_cv-synthetic-00000004",
        {"kind": "nested_cv"},
        metrics([("roc_auc.mean", None, None, 0.7), ("roc_auc.mean", None, None, 0.8)]),
    )
    with pytest.raises(CardError, match="duplicate summary metrics.*roc_auc.mean"):
        summary_metrics(path)


def test_summary_metrics_skip_fold_and_repeat_rows(tmp_path: Path) -> None:
    path = folder(
        tmp_path,
        "2026-nested_cv-synthetic-00000003",
        {"kind": "nested_cv"},
        metrics(
            [("roc_auc.mean", None, None, 0.7), ("roc_auc", 0, None, 0.6), ("roc_auc", 0, 1, 0.5)]
        ),
    )
    assert summary_metrics(path) == {"roc_auc.mean": 0.7}


def test_every_source_names_the_same_aliases() -> None:
    synthetic, private = run_selectors("synthetic"), run_selectors("private")
    assert set(synthetic) == set(private)
    assert set(synthetic) >= ALIASES_2026
    assert all(selector is not None for selector in private.values())
    assert unavailable_aliases("synthetic") == {"replication_2019", "stability_2019"}
    assert unavailable_aliases("private") == frozenset()


def test_the_committed_synthetic_runs_load() -> None:
    root = Path(__file__).resolve().parents[2] / "data" / "results"
    runs = load_runs("synthetic", root)
    replication = runs["replication_2026"]
    assert replication is not None and "model.aic" in replication.metrics
    assert runs["replication_2019"] is None
