"""Commands `fbgc ml split-2019` and `fbgc ml group-tests`."""

from __future__ import annotations

from pathlib import Path

import typer

from fbgc_ml.cli.common import (
    Source,
    commit,
    echo_json,
    ensure_private_out,
    ensure_tracking,
    finish,
    mlflow_store,
    results_root,
    synthetic_dir,
)
from fbgc_ml.data.analysis import load_private, load_synthetic
from fbgc_ml.replication.design import SPLIT_SEED, TEST_SIZE, r_split
from fbgc_ml.rsample.sample import SampleKind
from fbgc_ml.stats.effects import RESAMPLES
from fbgc_ml.stats.group_run import group_run
from fbgc_pipeline.anonymize.run import ANONYMIZED_DIR
from fbgc_pipeline.cli.common import private_zone

ROWS_2019 = 324


def split_2019() -> None:
    """Print `set.seed(50); sample(1:324, 70)` under both sampling kinds (no data needed)."""
    echo_json(
        {
            "seed": SPLIT_SEED,
            "rows": ROWS_2019,
            "test_size": TEST_SIZE,
            **{str(kind): r_split(ROWS_2019, kind).test_positions for kind in SampleKind},
        }
    )


def group_tests(
    source: Source = typer.Option(..., help="synthetic (data/synthetic) or private."),
    no_mlflow: bool = typer.Option(False, "--no-mlflow", help="Skip MLflow tracking."),
    resamples: int = typer.Option(RESAMPLES, help="Bootstrap resamples per group."),
    out: Path | None = typer.Option(None, help="Results root (default by source)."),
) -> None:
    """M vs F for every feature, scale correlations and the chapter-1 statistics."""
    ensure_private_out(source, out)
    ensure_tracking(not no_mlflow)
    if source is Source.SYNTHETIC:
        data = load_synthetic(synthetic_dir())
    else:
        data = load_private(private_zone().private_dir / ANONYMIZED_DIR)
    results = group_run(data, commit(), resamples)
    store = None if no_mlflow else mlflow_store(source)
    folder = finish(results, results_root(source, out), store)
    tests = results.tables["group_tests"]
    echo_json(
        {
            "run_id": results.run_id,
            "folder": folder.name,
            "features": len(tests),
            "then_tests": tests["then_test"].value_counts().to_dict(),
            "significant_bh_5pct": int((tests["p_bh"] < 0.05).sum()),
            "correlations": len(results.tables["correlations"]),
        }
    )
