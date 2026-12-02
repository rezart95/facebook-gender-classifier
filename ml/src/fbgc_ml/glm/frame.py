"""From a DataFrame to a binomial fit, with R's model-frame rules for numeric terms.

`glm(y ~ a + b, family = binomial, na.action = na.omit or na.exclude)` keeps the rows where the
response and every term are observed (both actions drop the same rows; na.exclude only pads
fitted values later). The design matrix is the intercept, then the terms in formula order.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fbgc_ml.glm.fit import GlmFit, glm_fit

INTERCEPT = "(Intercept)"


@dataclass(frozen=True)
class ModelFrame:
    x: np.ndarray
    y: np.ndarray
    names: list[str]
    rows: pd.Index  # the labels of the rows in use


def complete_rows(frame: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    return frame[list(columns)].notna().all(axis=1)


def model_frame(frame: pd.DataFrame, response: str, terms: Sequence[str]) -> ModelFrame:
    used = frame[complete_rows(frame, [response, *terms])]
    columns = [np.ones(len(used))] + [used[term].to_numpy(dtype=np.float64) for term in terms]
    return ModelFrame(
        x=np.column_stack(columns),
        y=used[response].to_numpy(dtype=np.float64),
        names=[INTERCEPT, *terms],
        rows=used.index,
    )


def fit_terms(frame: pd.DataFrame, response: str, terms: Sequence[str]) -> GlmFit:
    """`glm(response ~ terms, family = binomial)` on the complete rows of `frame`."""
    model = model_frame(frame, response, terms)
    return glm_fit(model.x, model.y, model.names)
