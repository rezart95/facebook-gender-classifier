"""Command `fbgc ml model`: the 2026 nested CV for each model and non-empty feature set."""

from __future__ import annotations

from enum import StrEnum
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
from fbgc_ml.cli.modern_common import chosen_profile, load_data, overall
from fbgc_ml.modern.feature_sets import feature_set
from fbgc_ml.modern.nested_run import nested_run
from fbgc_ml.modern.population import study_population
from fbgc_ml.modern.profiles import ProfileName

PARKED = {"nlp": "part 1c is parked"}


class ModelChoice(StrEnum):
    LOGIT_ENET = "logit_enet"
    LIGHTGBM = "lightgbm"
    STEPWISE_AIC = "stepwise_aic"
    ALL = "all"


class FeatureChoice(StrEnum):
    FACEBOOK = "facebook"
    SURVEY = "survey"
    NLP = "nlp"
    ALL = "all"
    EVERY = "every"


def model_names(choice: ModelChoice) -> list[str]:
    if choice is ModelChoice.ALL:
        return [c.value for c in ModelChoice if c is not ModelChoice.ALL]
    return [choice.value]


def set_names(choice: FeatureChoice) -> list[str]:
    if choice is FeatureChoice.EVERY:
        return [c.value for c in FeatureChoice if c is not FeatureChoice.EVERY]
    return [choice.value]


def model(
    source: Source = typer.Option(..., help="synthetic (data/synthetic) or private."),
    model_choice: ModelChoice = typer.Option(ModelChoice.ALL, "--model", help="One, or all."),
    features: FeatureChoice = typer.Option(FeatureChoice.EVERY, help="One set, or every."),
    profile: ProfileName | None = typer.Option(None, help="Default: full (private), light."),
    jobs: int = typer.Option(1, min=1, help="Worker processes (results do not depend on it)."),
    no_mlflow: bool = typer.Option(False, "--no-mlflow", help="Skip MLflow tracking."),
    out: Path | None = typer.Option(None, help="Results root (default by source)."),
) -> None:
    """Nested cross-validation of the 2026 models (grid and threshold chosen inside the folds)."""
    ensure_tracking(not no_mlflow)
    ensure_private_out(source, out)
    data = load_data(source)
    population = study_population(data)
    run_profile = chosen_profile(source, profile)
    typer.echo(f"population: {len(population.y)} ({int(population.y.sum())} M)")
    root = results_root(source, out)
    store = None if no_mlflow else mlflow_store(source)
    runs = []
    for set_name in set_names(features):
        chosen_set = feature_set(set_name, data.catalogue, data.features.columns)
        if not chosen_set.keys:
            typer.echo(f"{set_name}: no features; {PARKED.get(set_name, 'nothing to fit')}")
            continue
        for name in model_names(model_choice):
            results = nested_run(population, chosen_set, name, run_profile, jobs, commit())
            folder = finish(results, root, store)
            runs.append({"run_id": folder.name, **overall(results)})
    echo_json({"profile": run_profile.name, "runs": runs})
