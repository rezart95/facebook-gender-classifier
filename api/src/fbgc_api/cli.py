"""The `fbgc api` command group, registered into `fbgc` through the `fbgc.commands` entry point.

Commands import the app lazily, so `fbgc --help` does not load FastAPI.
"""

from __future__ import annotations

import typer

api_app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)


@api_app.callback()
def main() -> None:
    """The public read-only API: export its OpenAPI document."""
