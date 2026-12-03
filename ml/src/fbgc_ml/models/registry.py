"""The three models of the 2026 comparison, adjusted to a run profile."""

from __future__ import annotations

from dataclasses import replace

from fbgc_ml.models.gbm import LIGHTGBM
from fbgc_ml.models.logit_enet import LOGIT_ENET
from fbgc_ml.models.spec import ModelSpec
from fbgc_ml.models.stepwise_aic import stepwise_spec

MODEL_NAMES = ("logit_enet", "lightgbm", "stepwise_aic")


def model_spec(name: str, grid_points: int | None, max_step_columns: int | None) -> ModelSpec:
    """The named model; `grid_points` keeps the first points of its grid (smoke profile)."""
    if name == "stepwise_aic":
        return stepwise_spec(max_step_columns)
    spec = {"logit_enet": LOGIT_ENET, "lightgbm": LIGHTGBM}.get(name)
    if spec is None:
        raise ValueError(f"unknown model: {name}")
    return replace(spec, grid=spec.grid[:grid_points]) if grid_points is not None else spec
