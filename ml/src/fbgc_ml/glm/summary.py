"""`summary.glm` for the binomial family: estimates, standard errors, z and p values.

The dispersion is 1. The unscaled covariance is chol2inv(R[1:rank, 1:rank]) from the QR of the
last IRLS iteration, as summary.glm computes it; aliased terms keep NaN in every column.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtr

from fbgc_ml.glm.fit import GlmFit

TABLE_COLUMNS = ("feature_key", "estimate", "std_error", "stat", "p_value")


def standard_errors(fit: GlmFit) -> np.ndarray:
    """One standard error per column in the original order (NaN where aliased)."""
    errors = np.full(len(fit.names), np.nan)
    if fit.rank == 0:
        return errors
    r = fit.r_matrix[: fit.rank, : fit.rank]
    r_inverse = np.linalg.solve(r, np.eye(fit.rank))  # R is upper triangular
    covariance = r_inverse @ r_inverse.T
    errors[fit.pivot[: fit.rank]] = np.sqrt(np.diag(covariance))
    return errors


def coefficient_table(fit: GlmFit) -> pd.DataFrame:
    """The coefficient table in model order, with the column names of `coefficients.parquet`."""
    errors = standard_errors(fit)
    z = fit.coefficients / errors
    return pd.DataFrame(
        {
            "feature_key": fit.names,
            "estimate": fit.coefficients,
            "std_error": errors,
            "stat": z,
            "p_value": 2.0 * ndtr(-np.abs(z)),
        },
        columns=list(TABLE_COLUMNS),
    )
