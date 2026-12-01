"""`fbgc ml replicate --source private` end to end on a fake private zone (invented data only)."""

import re
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from fbgc_core.catalogue import default_catalogue
from fbgc_ml.data.legacy_2019 import load_legacy_2019
from fbgc_pipeline.anonymize.pseudonyms import profile_pids, usable_profiles
from fbgc_pipeline.cli import app
from fbgc_pipeline.extract.options import FaithfulOptions

SECRET = "fake-secret-" + "z" * 40


def fake_private_zone(bundle, private: Path) -> None:
    """An extraction table and anonymized tables for the fake people (one has no export)."""
    merged = load_legacy_2019(bundle.features, bundle.scales, bundle.info)
    gender = merged.label.map({1.0: "M", 0.0: "F"})
    profiles = pd.DataFrame(
        {"folder_code": merged.codes, "wave": 1, "status": "ok", "gender": gender}
    ).iloc[1:]
    (private / "extract").mkdir(parents=True)
    profiles.to_parquet(private / "extract" / f"faithful_{FaithfulOptions().label}.parquet")
    usable = usable_profiles(profiles)
    pids = profile_pids(usable, SECRET)
    people = pd.DataFrame(
        {
            "pid": pids,
            "wave": 1,
            "gender": usable["gender"].to_numpy(),
            "age_band": "all",
            "relationship": "unknown",
            "has_messages": True,
            "has_survey": True,
        }
    )
    to_key = default_catalogue().legacy_to_key()
    columns = [c for c in merged.table.columns if c in to_key]
    wide = merged.table.iloc[1:][columns].rename(columns=to_key).assign(pid=pids)
    long = wide.melt(id_vars="pid", var_name="feature_key", value_name="value").dropna()
    (private / "anonymized").mkdir()
    people.to_parquet(private / "anonymized" / "participants.parquet", index=False)
    long.to_parquet(private / "anonymized" / "features_long.parquet", index=False)


@pytest.fixture
def zone(legacy_bundle, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    private = tmp_path / "private"
    (tmp_path / "raw").mkdir()
    fake_private_zone(legacy_bundle, private)
    monkeypatch.setenv("FBGC_RAW_DIR", str(tmp_path / "raw"))
    monkeypatch.setenv("FBGC_PRIVATE_DIR", str(private))
    monkeypatch.setenv("FBGC_ID_SECRET", SECRET)
    return private


def test_the_private_replication_writes_both_runs_and_the_report(legacy_bundle, zone) -> None:
    args = [
        "ml",
        "replicate",
        "--source",
        "private",
        "--no-mlflow",
        "--features",
        str(legacy_bundle.features),
        "--scales",
        str(legacy_bundle.scales),
        "--info",
        str(legacy_bundle.info),
    ]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "items reproduced" in result.output
    assert "rows without a P-ID: 1" in result.output
    assert not re.search(r"QZ\d|P\d{3}", result.output)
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
    args = [
        "ml",
        "replicate",
        "--source",
        "private",
        "--no-mlflow",
        "--features",
        str(legacy_bundle.features),
        "--scales",
        str(legacy_bundle.scales),
        "--info",
        str(legacy_bundle.info),
    ]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1 and "FBGC_ID_SECRET is not set" in result.output
