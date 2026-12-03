"""Command `fbgc ml replicate`: the 2019 model, rerun.

--source private (the owner's machine): the 2019 feature table run and the 2026-faithful run,
both into FBGC_PRIVATE_DIR/results, plus the replication report (aggregates only).
--source synthetic: the replication-style run on data/synthetic, into data/results.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import typer

from fbgc_core.settings import PrivateZoneError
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
from fbgc_ml.data.legacy_2019 import load_legacy_2019
from fbgc_ml.data.pid_map import pids_by_code
from fbgc_ml.replication.report import render_report
from fbgc_ml.replication.runs import kind_check, legacy_run
from fbgc_ml.replication.runs_2026 import faithful_run, synthetic_run
from fbgc_ml.rsample.sample import SampleKind
from fbgc_pipeline.anonymize.run import ANONYMIZED_DIR
from fbgc_pipeline.cli.common import ensure_outside_repo, private_zone, write_report
from fbgc_pipeline.extract.options import FaithfulOptions

LAYOUT_KEYS = (
    "rows",
    "info_duplicate_dropped",
    "feature_duplicate_dropped",
    "labels",
    "scale_rows_matched",
    "scale_rows_matched_after_normalising",
    "scale_columns_dropped_numeric",
    "columns",
)


def run_synthetic(store: bool, out: Path | None) -> None:
    run = synthetic_run(load_synthetic(synthetic_dir()), commit())
    folder = finish(
        run.results,
        results_root(Source.SYNTHETIC, out),
        mlflow_store(Source.SYNTHETIC) if store else None,
    )
    metrics = run.outcome.metrics
    echo_json(
        {
            "run_id": run.results.run_id,
            "folder": folder.name,
            "step_null": run.outcome.paths["step_null"].stopped,
            "thesis_model_aic": metrics["model.aic"],
            "test_accuracy_at_0.5": metrics["test.accuracy_at_0.5"],
        }
    )


def run_private(
    kind: SampleKind,
    paths: tuple[Path, Path, Path],
    extraction: Path | None,
    store: bool,
    out: Path | None,
) -> None:
    ensure_private_out(Source.PRIVATE, out)
    ensure_outside_repo(*paths)
    zone = private_zone()
    try:
        secret = zone.require_id_secret()
    except PrivateZoneError as error:
        typer.echo(str(error))
        raise typer.Exit(1) from None
    legacy = load_legacy_2019(*paths)
    source = (
        extraction or zone.private_dir / "extract" / f"faithful_{FaithfulOptions().label}.parquet"
    )
    ensure_outside_repo(source)
    pid_map, ambiguous = pids_by_code(pd.read_parquet(source), secret)
    data = load_private(zone.private_dir / ANONYMIZED_DIR)
    root = results_root(Source.PRIVATE, out)
    track = mlflow_store(Source.PRIVATE) if store else None
    then = legacy_run(legacy, kind, commit())
    faithful = faithful_run(data, legacy, pid_map, kind, commit())
    for run in (then, faithful):
        finish(run.results, root, track)
    checks = {str(k): kind_check(legacy, k) for k in SampleKind}
    layout = {key: legacy.report[key] for key in LAYOUT_KEYS}
    layout["ambiguous_codes_left_out"] = ambiguous
    dropped = legacy.report["scale_columns_dropped_2019"]
    layout["scale_columns_dropped_2019"] = len(dropped) if isinstance(dropped, list) else 0
    text = render_report(then, checks, layout, faithful)
    write_report(root / f"replication-{kind}.md", text)
    typer.echo(text)


def replicate(
    source: Source = typer.Option(Source.PRIVATE, help="private (2019 files) or synthetic."),
    sample_kind: SampleKind = typer.Option(SampleKind.REJECTION, help="R's sample.kind."),
    features: Path | None = typer.Option(None, help="dati_mess_wall_parole.RData (private)."),
    scales: Path | None = typer.Option(None, help="datiScale_w1w2.Rdata (private)."),
    info: Path | None = typer.Option(None, help="dati_info.RData (private)."),
    extraction: Path | None = typer.Option(
        None, help="Extraction Parquet (default: the fixed faithful one)."
    ),
    no_mlflow: bool = typer.Option(False, "--no-mlflow", help="Skip MLflow tracking."),
    out: Path | None = typer.Option(None, help="Results root (default by source)."),
) -> None:
    """Rerun the 2019 stepwise model and compare it with the thesis."""
    ensure_tracking(not no_mlflow)
    if source is Source.SYNTHETIC:
        run_synthetic(not no_mlflow, out)
        return
    if features is None or scales is None or info is None:
        typer.echo("the private run needs --features, --scales and --info")
        raise typer.Exit(2)
    run_private(sample_kind, (features, scales, info), extraction, not no_mlflow, out)
