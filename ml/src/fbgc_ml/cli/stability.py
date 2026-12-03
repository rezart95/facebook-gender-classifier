"""Command `fbgc ml stability`: bootstrap-stepwise selection frequencies.

--era 2026 (synthetic or private): the study population on every feature.
--era 2019 (private only): the 2019 table's training rows, from the three 2019 files.
"""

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
)
from fbgc_ml.cli.modern_common import Era, chosen_profile, load_data, overall
from fbgc_ml.data.legacy_2019 import load_legacy_2019
from fbgc_ml.modern.population import study_population
from fbgc_ml.modern.profiles import ProfileName
from fbgc_ml.modern.stability_run import stability_2019, stability_2026
from fbgc_ml.rsample.sample import SampleKind
from fbgc_pipeline.cli.common import ensure_outside_repo

STABILITY_SUMMARY = (
    "bootstrap.count",
    "glm_errors",
    "full.terms",
    "size.median",
    "reproduces_full_selection",
)


def stability(
    source: Source = typer.Option(..., help="synthetic (data/synthetic) or private."),
    era: Era = typer.Option(Era.NOW, help="2026 features, or the 2019 table (private)."),
    profile: ProfileName | None = typer.Option(None, help="Default: full (private), light."),
    jobs: int = typer.Option(1, min=1, help="Worker processes (results do not depend on it)."),
    sample_kind: SampleKind = typer.Option(SampleKind.REJECTION, help="R's sample.kind (2019)."),
    features: Path | None = typer.Option(None, help="dati_mess_wall_parole.RData (2019)."),
    scales: Path | None = typer.Option(None, help="datiScale_w1w2.Rdata (2019)."),
    info: Path | None = typer.Option(None, help="dati_info.RData (2019)."),
    no_mlflow: bool = typer.Option(False, "--no-mlflow", help="Skip MLflow tracking."),
    out: Path | None = typer.Option(None, help="Results root (default by source)."),
) -> None:
    """How often each feature enters step() across bootstrap resamples."""
    ensure_tracking(not no_mlflow)
    ensure_private_out(source, out)
    run_profile = chosen_profile(source, profile)
    if era is Era.THEN and source is not Source.PRIVATE:
        typer.echo("--era 2019 reads the 2019 files: private only")
        raise typer.Exit(2)
    root = results_root(source, out)  # a private run checks FBGC_PRIVATE_DIR before any work
    store = None if no_mlflow else mlflow_store(source)
    if era is Era.THEN:
        if features is None or scales is None or info is None:
            typer.echo("--era 2019 needs --features, --scales and --info")
            raise typer.Exit(2)
        ensure_outside_repo(features, scales, info)
        legacy = load_legacy_2019(features, scales, info)
        results = stability_2019(legacy, sample_kind, run_profile, jobs, commit())
    else:
        population = study_population(load_data(source))
        results = stability_2026(population, run_profile, jobs, commit())
    folder = finish(results, root, store)
    echo_json({"run_id": folder.name, **overall(results, STABILITY_SUMMARY)})
