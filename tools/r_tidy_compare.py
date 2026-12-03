"""Compare the tidy R results (r-reference/tidy/) with the committed Python results.

The Python side is the synthetic replication run and the synthetic group-tests run under the
results root, found by `kind` and `source` in run.json (never by hash). Prints one line per
compared item and exits 1 when any item disagrees or is missing on either side.

    uv run python tools/r_tidy_compare.py <R output dir> <results root>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from r_compare_rules import metric_tolerance
from r_tidy_tables import (
    Check,
    coefficient_checks,
    group_test_checks,
    metric_checks,
    split_check,
    stepwise_checks,
    threshold_checks,
)


class CompareError(ValueError):
    """The inputs of the comparison are missing or ambiguous."""


def find_run(root: Path, kind: str) -> Path:
    found = []
    for run_file in sorted(root.glob("*/run.json")):
        run = json.loads(run_file.read_text(encoding="utf-8"))
        if run.get("kind") == kind and run.get("source") == "synthetic":
            found.append(run_file.parent)
    if len(found) != 1:
        raise CompareError(f"expected one synthetic {kind} run under {root}, found {len(found)}")
    return found[0]


def overall_metrics(folder: Path) -> dict[str, float]:
    """Summary rows only: fold (and, once 2b adds it, repeat) null."""
    frame = pd.read_parquet(folder / "metrics.parquet")
    summary = frame["fold"].isna()
    if "repeat" in frame.columns:
        summary &= frame["repeat"].isna()
    rows = frame[summary]
    return dict(zip(rows["metric"].astype(str), rows["value"].astype(float), strict=True))


def read_r(out: Path, name: str) -> dict:
    path = out / name
    if not path.is_file():
        raise CompareError(f"the R run wrote no {name}")
    return json.loads(path.read_text(encoding="utf-8"))


def compare(out: Path, root: Path) -> list[Check]:
    replication = find_run(root, "replication")
    group = find_run(root, "group_tests")
    python_metrics = {**overall_metrics(replication), **overall_metrics(group)}
    r_metrics = {**read_r(out, "metrics.json"), **read_r(out, "chapter1.json")}
    names = sorted(name for name in set(python_metrics) | set(r_metrics) if metric_tolerance(name))

    def pair(folder: Path, python_table: str, r_file: str) -> tuple[pd.DataFrame, dict]:
        return pd.read_parquet(folder / f"{python_table}.parquet"), read_r(out, r_file)

    return [
        split_check(*pair(replication, "split_2019", "split.json")),
        *stepwise_checks(*pair(replication, "stepwise", "stepwise.json")),
        *coefficient_checks(*pair(replication, "coefficients", "coefficients.json")),
        *threshold_checks(*pair(replication, "thresholds", "thresholds.json")),
        *group_test_checks(*pair(group, "group_tests", "group_tests.json")),
        *metric_checks(names, python_metrics, r_metrics),
    ]


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: python tools/r_tidy_compare.py <R output dir> <results root>")
        return 2
    try:
        checks = compare(Path(argv[0]), Path(argv[1]))
    except CompareError as error:
        print(f"FAIL  {error}")
        return 1
    for check in checks:
        print(f"{'ok  ' if check.ok else 'FAIL'}  {check.item}: {check.detail}")
    failed = sum(not check.ok for check in checks)
    print(f"{len(checks) - failed} of {len(checks)} items agree")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
