"""The `fbgc api` command group, registered into `fbgc` through the `fbgc.commands` entry point.

Commands import the app lazily, so `fbgc --help` does not load FastAPI.
"""

from __future__ import annotations

from pathlib import Path

import typer

api_app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)


@api_app.callback()
def main() -> None:
    """The public read-only API: export its OpenAPI document."""


@api_app.command()
def openapi(
    out: Path = typer.Option(Path("api/openapi.json"), help="Where to write the document."),
) -> None:
    """Write the OpenAPI document (commit it: the site's typed client is built from it)."""
    from fbgc_api.openapi_doc import openapi_text

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(openapi_text(), encoding="utf-8", newline="\n")
    typer.echo(f"wrote {out}")
