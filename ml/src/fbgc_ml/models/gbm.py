"""LightGBM, made deterministic: one thread, row-wise histograms, a fixed seed.

LightGBM handles missing values natively, so no imputation; balanced class weights.
"""

from __future__ import annotations

from typing import Any

from lightgbm import LGBMClassifier

from fbgc_ml.models.spec import ModelSpec, Params

GRID: tuple[Params, ...] = tuple(
    {"num_leaves": leaves, "min_child_samples": child, "n_estimators": trees}
    for leaves in (4, 8)
    for child in (20, 10)
    for trees in (100, 300)
)
FIXED: Params = {
    "objective": "binary",
    "learning_rate": 0.05,
    "colsample_bytree": 0.5,
    "subsample": 1.0,
    "reg_lambda": 1.0,
    "class_weight": "balanced",
    "deterministic": True,
    "force_row_wise": True,
    "n_jobs": 1,
    "verbose": -1,
}


def build(params: Params, seed: int) -> LGBMClassifier:
    return LGBMClassifier(**FIXED, **params, random_state=seed)


def diagnostics(model: Any) -> dict[str, float]:
    used = model.booster_.feature_importance(importance_type="split") > 0
    return {"n_features": float(model.n_features_in_), "features_used": float(used.sum())}


LIGHTGBM = ModelSpec("lightgbm", GRID, True, build, diagnostics)
