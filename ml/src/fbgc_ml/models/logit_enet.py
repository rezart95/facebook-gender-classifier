"""Elastic-net logistic regression: impute, drop constant columns, standardise, saga.

Penalties are set with `l1_ratio` and `C` only (`penalty` is deprecated in scikit-learn 1.8
and removed in 1.10). tol 1e-3: at 1e-4 a 14-point sweep on the synthetic `all` set took about
80 s against 13 s, for the same chosen points.
"""

from __future__ import annotations

from typing import Any

from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fbgc_ml.models.spec import ModelSpec, Params

C_VALUES = (0.01, 0.0316, 0.1, 0.316, 1.0, 3.16, 10.0)
L1_RATIOS = (1.0, 0.5)
GRID: tuple[Params, ...] = tuple({"C": c, "l1_ratio": r} for c in C_VALUES for r in L1_RATIOS)
MAX_ITER = 5000
TOLERANCE = 1e-3


def build(params: Params, seed: int) -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("constant", VarianceThreshold(0.0)),
            ("scale", StandardScaler()),
            (
                "logit",
                LogisticRegression(
                    solver="saga",
                    C=float(params["C"]),
                    l1_ratio=float(params["l1_ratio"]),
                    max_iter=MAX_ITER,
                    tol=TOLERANCE,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )


def diagnostics(pipeline: Any) -> dict[str, float]:
    logit = pipeline.named_steps["logit"]
    return {
        "n_features": float(len(pipeline[:-1].get_feature_names_out())),
        "nonzero_coefficients": float((logit.coef_ != 0).sum()),
        "iterations": float(logit.n_iter_.max()),
    }


LOGIT_ENET = ModelSpec("logit_enet", GRID, True, build, diagnostics)
