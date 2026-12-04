"""The `fbgc ml` command group, registered into `fbgc` through the `fbgc.commands` entry point."""

from __future__ import annotations

# `ml_app` is bound first: the submodules import `fbgc_pipeline.cli`, whose import registers the
# plugins and so loads `fbgc_ml.cli:ml_app`; commands are added to the same object below.
from fbgc_ml.cli.app import ml_app

# isort: split
from fbgc_ml.cli.analyses import group_tests, split_2019
from fbgc_ml.cli.cards import cards
from fbgc_ml.cli.model import model
from fbgc_ml.cli.publish import publish
from fbgc_ml.cli.replicate import replicate
from fbgc_ml.cli.stability import stability

ml_app.command("split-2019")(split_2019)
ml_app.command()(replicate)
ml_app.command("group-tests")(group_tests)
ml_app.command()(publish)
ml_app.command()(cards)
ml_app.command()(model)
ml_app.command()(stability)

__all__ = ["ml_app"]
