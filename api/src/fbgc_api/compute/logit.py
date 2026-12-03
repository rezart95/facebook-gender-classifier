"""A visitor's logistic regression: R's model-frame rules, the 2a `glm.fit` port, R's warnings.

Rows are the labelled participants given (all, or the 2019 training rows) with every chosen
feature observed (complete cases, as `glm` with na.omit); the terms keep the given order after
the intercept. At least 30 rows and 10 per class are required. The separation flag is raised
when R would warn "fitted probabilities numerically 0 or 1", the fit did not converge, or any
training row is fitted below 1e-6 or above 1 - 1e-6.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from fbgc_api.compute.cv import FIT_ERRORS, quick_cv
from fbgc_api.compute.odds import odds_ratio
from fbgc_api.compute.refusal import ComputeRefusalError
from fbgc_ml.glm.fit import GlmFit
from fbgc_ml.glm.frame import complete_rows, fit_terms
from fbgc_ml.glm.summary import coefficient_table
from fbgc_ml.replication.flaws import separation_metrics
from fbgc_ml.replication.model_run import RESPONSE

MIN_ROWS = 30
MIN_PER_CLASS = 10


def check_features(features: Sequence[str]) -> None:
    """Refuse (`bad_features`) a repeated feature or one named like the response column."""
    repeated = sorted({name for name in features if list(features).count(name) > 1})
    if repeated or RESPONSE in features:
        raise ComputeRefusalError(
            "bad_features",
            "features must be distinct and none may be named " + repr(RESPONSE),
            {"repeated": repeated, "reserved": RESPONSE in features},
        )


def model_rows(frame: pd.DataFrame, features: Sequence[str]) -> tuple[pd.DataFrame, int]:
    labelled = frame[frame[RESPONSE].notna()]
    complete = labelled[complete_rows(labelled, features)]
    return complete[[*features, RESPONSE]], len(labelled) - len(complete)


def check_rows(rows: pd.DataFrame) -> None:
    n_m = int((rows[RESPONSE] == 1.0).sum())
    n_f = int((rows[RESPONSE] == 0.0).sum())
    if len(rows) < MIN_ROWS or min(n_m, n_f) < MIN_PER_CLASS:
        raise ComputeRefusalError(
            "too_few_rows",
            f"needs at least {MIN_ROWS} complete rows and {MIN_PER_CLASS} per class",
            {"n_used": len(rows), "n_m": n_m, "n_f": n_f},
        )


def coefficients(fit: GlmFit) -> list[dict[str, Any]]:
    table = coefficient_table(fit)
    columns = (table[name].to_numpy(dtype=float) for name in ("estimate", "std_error", "stat"))
    estimate, error, z = columns
    p_value = table["p_value"].to_numpy(dtype=float)
    return [
        {
            "term": term,
            "estimate": float(estimate[i]),
            "std_error": float(error[i]),
            "z": float(z[i]),
            "p_value": float(p_value[i]),
            "odds_ratio": odds_ratio(float(estimate[i])),
        }
        for i, term in enumerate(fit.names)
    ]


def separation(fit: GlmFit) -> dict[str, Any]:
    measured = separation_metrics(fit)
    share = measured["separation.share_fitted_extreme"]
    return {
        "flag": bool(fit.fitted_at_zero_or_one or not fit.converged or share > 0),
        "max_abs_estimate_over_se": measured["separation.max_abs_z"],
        "share_fitted_at_0_or_1": share,
    }


def logit_report(frame: pd.DataFrame, features: Sequence[str], cv_folds: int) -> dict[str, Any]:
    """`frame` holds the candidate rows: feature columns plus `y` (1 M, 0 F, NaN unlabelled)."""
    check_features(features)
    rows, dropped = model_rows(frame, features)
    check_rows(rows)
    try:
        fit = fit_terms(rows, RESPONSE, features)
    except FIT_ERRORS as error:
        raise ComputeRefusalError("fit_failed", str(error)) from None
    return {
        "features": list(features),
        "n_used": fit.n,
        "n_dropped_missing": dropped,
        "coefficients": coefficients(fit),
        "aliased": fit.aliased,
        "deviance": fit.deviance,
        "null_deviance": fit.null_deviance,
        "aic": fit.aic,
        "iterations": fit.iterations,
        "converged": fit.converged,
        "warnings": list(fit.warnings),
        "separation": separation(fit),
        "cv": quick_cv(rows, features, cv_folds) if cv_folds else None,
    }
