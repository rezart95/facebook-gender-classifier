"""The 2026-model rows of the model card name metrics that 2b's synthetic results really have.

If this fails, 2b named a metric differently: print its names with
`uv run python -c "from pathlib import Path; from fbgc_ml.results.summary import run_records,
summary_metrics; [print(r['run_id'], sorted(summary_metrics(f))) for f, r in
run_records(Path('data/results')) if r['kind'] in ('nested_cv', 'stability')]"`
and correct NESTED_CV_ROWS / STABILITY_ROWS in fbgc_ml/cards/sources_2026.py.
"""

import json
from pathlib import Path

import pandas as pd

from fbgc_ml.cards.sources_2026 import NESTED_CV_ROWS, STABILITY_ROWS
from fbgc_ml.results.summary import run_records, summary_metrics

RESULTS = Path(__file__).resolve().parents[2] / "data" / "results"


def missing_names(root: Path) -> list[str]:
    """Rows whose metric no synthetic run of its kind holds (the union over runs counts)."""
    seen: dict[str, set[str]] = {"nested_cv": set(), "stability": set()}
    for folder, record in run_records(root):
        if record.get("kind") in seen and record.get("source") == "synthetic":
            seen[record["kind"]] |= set(summary_metrics(folder))
    missing = [f"no synthetic {kind} run" for kind, names in seen.items() if not names]
    for kind, rows in (("nested_cv", NESTED_CV_ROWS), ("stability", STABILITY_ROWS)):
        if seen[kind]:
            missing += [
                f"{kind} {row}: {name}" for row, name in rows.items() if name not in seen[kind]
            ]
    return missing


def fake_run(root: Path, run_id: str, kind: str, names: list[str]) -> None:
    folder = root / run_id
    folder.mkdir(parents=True)
    record = {"run_id": run_id, "kind": kind, "source": "synthetic"}
    (folder / "run.json").write_text(json.dumps(record), encoding="utf-8")
    frame = pd.DataFrame({"metric": names, "repeat": None, "fold": None, "value": 0.5})
    frame.astype({"repeat": "Int64", "fold": "Int64"}).to_parquet(folder / "metrics.parquet")


def test_the_check_names_each_missing_row(tmp_path: Path) -> None:
    assert missing_names(tmp_path) == ["no synthetic nested_cv run", "no synthetic stability run"]
    names = list(NESTED_CV_ROWS.values())
    fake_run(tmp_path, "2026-nested_cv-synthetic-00000001", "nested_cv", names[:-1])
    fake_run(tmp_path, "2026-nested_cv-synthetic-00000002", "nested_cv", names[-1:])
    fake_run(
        tmp_path,
        "2026-stability-synthetic-00000003",
        "stability",
        list(STABILITY_ROWS.values())[:1],
    )
    assert missing_names(tmp_path) == [
        f"stability {row}: {name}" for row, name in list(STABILITY_ROWS.items())[1:]
    ]


def test_every_2026_row_exists_in_the_committed_2b_results() -> None:
    assert missing_names(RESULTS) == []
