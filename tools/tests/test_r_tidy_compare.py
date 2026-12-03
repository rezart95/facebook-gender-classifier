"""tools/r_tidy_compare.py on the committed synthetic results and a fake R output made from them."""

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from r_compare_rules import metric_tolerance
from r_tidy_compare import CompareError, compare, main, overall_metrics

RESULTS = Path(__file__).resolve().parents[2] / "data" / "results"


def committed(kind: str) -> Path:
    found = [p.parent for p in RESULTS.glob("*/run.json") if f"-{kind}-synthetic-" in p.parent.name]
    assert len(found) == 1
    return found[0]


def columns(frame: pd.DataFrame) -> dict:
    return {c: [None if pd.isna(v) else v for v in frame[c].tolist()] for c in frame.columns}


def write(out: Path, name: str, payload: dict) -> None:
    (out / name).write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def setup(tmp_path: Path) -> tuple[Path, Path]:
    """A results root with the two committed runs, and the R output they would give."""
    root, out = tmp_path / "results", tmp_path / "r"
    out.mkdir()
    replication, group = committed("replication"), committed("group_tests")
    for folder in (replication, group):
        shutil.copytree(folder, root / folder.name)
    metrics = overall_metrics(replication)
    write(out, "metrics.json", {k: v for k, v in metrics.items() if metric_tolerance(k)})
    write(out, "chapter1.json", overall_metrics(group))
    split = pd.read_parquet(replication / "split_2019.parquet")
    write(out, "split.json", {"test_pids": split.loc[split["split"] == "test", "pid"].tolist()})
    steps = pd.read_parquet(replication / "stepwise.parquet").assign(path="null")
    write(out, "stepwise.json", columns(steps))
    for table in ("coefficients", "thresholds"):
        write(out, f"{table}.json", columns(pd.read_parquet(replication / f"{table}.parquet")))
    tests = pd.read_parquet(group / "group_tests.parquet")
    columns_r = ["feature_key", "n_f", "n_m", "then_test", "then_stat", "then_p"]
    write(out, "group_tests.json", columns(tests[columns_r]))
    return out, root


def edit(out: Path, name: str, change) -> None:
    payload = json.loads((out / name).read_text(encoding="utf-8"))
    change(payload)
    write(out, name, payload)


def failures(out: Path, root: Path) -> list[str]:
    return [f"{c.item}: {c.detail}" for c in compare(out, root) if not c.ok]


def test_identical_results_agree(setup: tuple[Path, Path]) -> None:
    out, root = setup
    assert failures(out, root) == []
    assert main([str(out), str(root)]) == 0


def test_a_fit_within_1e_6_agrees_and_beyond_it_fails(setup: tuple[Path, Path]) -> None:
    out, root = setup
    edit(out, "metrics.json", lambda m: m.update({"model.aic": m["model.aic"] * (1 + 1e-8)}))
    assert failures(out, root) == []
    edit(out, "metrics.json", lambda m: m.update({"model.aic": m["model.aic"] * (1 + 1e-5)}))
    assert [f.split(":")[0] for f in failures(out, root)] == ["metric model.aic"]


def test_counts_are_exact(setup: tuple[Path, Path]) -> None:
    out, root = setup
    edit(out, "metrics.json", lambda m: m.update({"test.tp_at_0.42": m["test.tp_at_0.42"] + 1}))
    assert [f.split(":")[0] for f in failures(out, root)] == ["metric test.tp_at_0.42"]


def test_p_values_use_the_loose_relative_tolerance(setup: tuple[Path, Path]) -> None:
    out, root = setup
    name = "s1_1.wilcox.p"
    edit(out, "chapter1.json", lambda m: m.update({name: m[name] * (1 + 5e-5)}))
    assert failures(out, root) == []
    edit(out, "chapter1.json", lambda m: m.update({name: m[name] * 1.01}))
    assert [f.split(":")[0] for f in failures(out, root)] == [f"metric {name}"]


def test_a_missing_metric_fails(setup: tuple[Path, Path]) -> None:
    out, root = setup
    edit(out, "metrics.json", lambda m: m.pop("cv.threshold"))
    assert failures(out, root) == ["metric cv.threshold: missing in R"]


def test_a_different_then_test_or_split_fails(setup: tuple[Path, Path]) -> None:
    out, root = setup
    edit(out, "group_tests.json", lambda t: t["then_test"].__setitem__(0, "student"))
    edit(out, "split.json", lambda s: s["test_pids"].pop())
    found = [f.split(":")[0] for f in failures(out, root)]
    assert found == ["split", "group tests"]


def test_odds_ratios_compare_on_the_log_scale(setup: tuple[Path, Path]) -> None:
    out, root = setup
    name = next(k for k in json.loads((out / "metrics.json").read_text()) if k.startswith("or."))
    edit(out, "metrics.json", lambda m: m.update({name: m[name] * 1.001}))
    assert [f.split(":")[0] for f in failures(out, root)] == [f"metric {name}"]


def test_runs_are_found_by_kind_and_source(setup: tuple[Path, Path]) -> None:
    out, root = setup
    replication = committed("replication")
    shutil.copytree(replication, root / "2026-replication-synthetic-00000000")
    with pytest.raises(CompareError, match="expected one synthetic replication run"):
        compare(out, root)
    assert main([str(out), str(root)]) == 1


def test_a_missing_r_file_is_an_error(setup: tuple[Path, Path]) -> None:
    out, root = setup
    (out / "thresholds.json").unlink()
    with pytest.raises(CompareError, match="the R run wrote no thresholds.json"):
        compare(out, root)
