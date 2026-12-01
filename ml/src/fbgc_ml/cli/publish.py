"""Command `fbgc ml publish --from DIR --db URL`: results folders into the database.

The same guards as `fbgc load --private`: a private run goes only to a local database, never
while PGHOSTADDR/PGSERVICE could redirect it, and never into a SQLite file inside the repo.
"""

from __future__ import annotations

import os
from pathlib import Path

import typer
from sqlalchemy import make_url
from sqlalchemy.exc import ArgumentError

from fbgc_ml.cli.common import echo_json
from fbgc_ml.publish.publish import PublishError, publish_runs
from fbgc_ml.results.folder import read_results, run_folders
from fbgc_ml.results.schema import ResultsError
from fbgc_pipeline.cli.database import LIBPQ_REDIRECTS, URL_HELP, sqlite_file_inside_repo


def publish(
    source: Path = typer.Option(..., "--from", help="A results folder or a folder of them."),
    database_url: str = typer.Option(..., "--db", envvar="DATABASE_URL", help=URL_HELP),
) -> None:
    """Publish results (idempotent: one transaction per run, rows replaced)."""
    try:
        parsed = make_url(database_url)
    except (ArgumentError, ValueError):
        typer.echo("the database URL is not valid")
        raise typer.Exit(1) from None
    try:
        runs = [read_results(folder) for folder in run_folders(source)]
    except (ResultsError, OSError) as error:
        typer.echo(str(error))
        raise typer.Exit(1) from None
    if not runs:
        typer.echo("no results folder found")
        raise typer.Exit(1)
    private = any(run.run["source"] == "private" for run in runs)
    if private and (LIBPQ_REDIRECTS & os.environ.keys() or sqlite_file_inside_repo(parsed)):
        typer.echo("private results go only to a local database outside the repository")
        raise typer.Exit(1)
    try:
        summary = publish_runs(parsed, runs)
    except PublishError as error:
        typer.echo(str(error))
        raise typer.Exit(1) from None
    echo_json(summary)
