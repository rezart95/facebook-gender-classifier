"""Command line for the pipeline (`uv run fbgc --help`). One module per command group."""

from __future__ import annotations

from importlib.metadata import entry_points

from fbgc_pipeline.cli.anonymization import anonymize
from fbgc_pipeline.cli.app import app
from fbgc_pipeline.cli.database import load
from fbgc_pipeline.cli.demo import fake_profiles, trace
from fbgc_pipeline.cli.extraction import extract, inventory
from fbgc_pipeline.cli.synthetic import synth_data
from fbgc_pipeline.cli.validation import calibrate_dictionary, golden

app.command()(inventory)
app.command()(extract)
app.command()(golden)
app.command("calibrate-dictionary")(calibrate_dictionary)
app.command()(anonymize)
app.command("synth-data")(synth_data)
app.command("fake-profiles")(fake_profiles)
app.command()(trace)
app.command()(load)

PLUGIN_GROUP = "fbgc.commands"


def register_plugins() -> None:
    """Add command groups that other workspace packages declare (`fbgc ml` from fbgc_ml)."""
    for entry in sorted(entry_points(group=PLUGIN_GROUP), key=lambda found: found.name):
        app.add_typer(entry.load(), name=entry.name)


register_plugins()

__all__ = ["app"]
