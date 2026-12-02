"""`fbgc ml replicate --source private` end to end on a fake private zone (invented data only)."""

import re
import subprocess
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from fbgc_pipeline.cli import app

REPO = Path(__file__).resolve().parents[2]


def private_args(bundle, *extra: str) -> list[str]:
    return [
        "ml",
        "replicate",
        "--source",
        "private",
        "--no-mlflow",
        "--features",
        str(bundle.features),
        "--scales",
        str(bundle.scales),
        "--info",
        str(bundle.info),
        *extra,
    ]


def git_status() -> str:
    run = subprocess.run(
        ["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True, check=True
    )
    return run.stdout


def test_the_private_replication_writes_both_runs_and_the_report(
    legacy_bundle, zone, tmp_path: Path, id_secret: str
) -> None:
    before = {p for p in tmp_path.rglob("*")}
    status = git_status()
    result = CliRunner().invoke(app, private_args(legacy_bundle))
    assert result.exit_code == 0, result.output
    assert "items reproduced" in result.output
    assert "rows without a P-ID: 1" in result.output
    assert not re.search(r"QZ\d|P\d{3}", result.output)
    assert id_secret not in result.output
    written = {p for p in tmp_path.rglob("*")} - before
    assert written and all(p.is_relative_to(zone) for p in written)
    assert git_status() == status
    folders = sorted(p.name for p in (zone / "results").iterdir() if p.is_dir())
    assert [name.rsplit("-", 1)[0] for name in folders] == [
        "2019-replication-private",
        "2026-replication-private",
    ]
    report = (zone / "results" / "replication-rejection.md").read_text(encoding="utf-8")
    assert report.strip() == result.output.strip()
    split = pd.read_parquet(zone / "results" / folders[1] / "split_2019.parquet")
    assert len(split) == 323


def test_the_private_replication_needs_the_id_secret(
    legacy_bundle, zone, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FBGC_ID_SECRET")
    result = CliRunner().invoke(app, private_args(legacy_bundle))
    assert result.exit_code == 1 and "FBGC_ID_SECRET is not set" in result.output
