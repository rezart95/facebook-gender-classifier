"""The Typer group behind `fbgc ml`. Commands are added in `fbgc_ml.cli`."""

from __future__ import annotations

import typer

ml_app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)


@ml_app.callback()
def main() -> None:
    """Statistics and models: the 2019 replication, group tests, publishing results."""
