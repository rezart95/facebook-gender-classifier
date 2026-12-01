"""The `fbgc ml` command group, registered into `fbgc` through the `fbgc.commands` entry point."""

from __future__ import annotations

from fbgc_ml.cli.app import ml_app

__all__ = ["ml_app"]
