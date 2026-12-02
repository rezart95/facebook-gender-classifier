"""R's `drop1.glm` and `add1.glm` tables (stats add.R, R 4.6.2), for numeric main-effect terms.

- drop1 refits the current model's own rows without each term.
- add1 refits every candidate on a *combined* frame: the rows where the response, the current
  terms and every candidate term are all observed. With missing values that is fewer rows
  than the current model uses (R warns "using the n/N rows from a combined fit").
- Both tables turn deviances into AIC = deviance + k * rank, then shift the whole column so
  the `<none>` row equals the current model's own AIC (extractAIC).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fbgc_ml.glm.fit import GlmFit, glm_fit
from fbgc_ml.glm.frame import INTERCEPT, fit_terms, model_frame

NONE = "<none>"


@dataclass(frozen=True)
class CurrentModel:
    terms: list[str]
    fit: GlmFit


@dataclass(frozen=True)
class Candidate:
    action: str  # "none", "-" or "+"
    term: str | None
    df: float  # NaN on the <none> row
    deviance: float
    aic: float

    @property
    def label(self) -> str:
        return NONE if self.term is None else self.term


def current_model(frame: pd.DataFrame, response: str, terms: Sequence[str]) -> CurrentModel:
    return CurrentModel(list(terms), fit_terms(frame, response, terms))


def _shifted(model: CurrentModel, dfs: list[float], devs: list[float], k: float) -> list[float]:
    aic = [dev + k * df for dev, df in zip(devs, dfs, strict=True)]
    shift = model.fit.aic - aic[0]
    return [value + shift for value in aic]


def drop_table(frame: pd.DataFrame, response: str, model: CurrentModel, k: float = 2.0):
    """drop1(fit): the <none> row, then one row per term in model order."""
    design = model_frame(frame, response, model.terms)
    ranks, devs = [float(model.fit.rank)], [model.fit.deviance]
    for position in range(1, len(design.names)):
        keep = [i for i in range(len(design.names)) if i != position]
        refit = glm_fit(design.x[:, keep], design.y, [design.names[i] for i in keep])
        ranks.append(float(refit.rank))
        devs.append(refit.deviance)
    aic = _shifted(model, ranks, devs, k)
    rows = [Candidate("none", None, np.nan, devs[0], aic[0])]
    for term, rank, dev, value in zip(model.terms, ranks[1:], devs[1:], aic[1:], strict=True):
        rows.append(Candidate("-", term, ranks[0] - rank, dev, value))
    return rows


def add_table(
    frame: pd.DataFrame,
    response: str,
    model: CurrentModel,
    candidates: Sequence[str],
    k: float = 2.0,
) -> tuple[list[Candidate], int]:
    """add1(fit, candidates) and the number of rows of the combined frame (no rows: no fit)."""
    combined = model_frame(frame, response, [*model.terms, *candidates])
    if len(combined.y) == 0:
        return [], 0
    width = 1 + len(model.terms)
    base = glm_fit(combined.x[:, :width], combined.y, [INTERCEPT, *model.terms])
    ranks, devs = [float(base.rank)], [base.deviance]
    for offset in range(len(candidates)):
        columns = [*range(width), width + offset]
        refit = glm_fit(combined.x[:, columns], combined.y, [combined.names[i] for i in columns])
        ranks.append(float(refit.rank))
        devs.append(refit.deviance)
    aic = _shifted(model, ranks, devs, k)
    rows = [Candidate("none", None, np.nan, devs[0], aic[0])]
    for term, rank, dev, value in zip(candidates, ranks[1:], devs[1:], aic[1:], strict=True):
        rows.append(Candidate("+", term, rank - ranks[0], dev, value))
    return rows, len(combined.y)
