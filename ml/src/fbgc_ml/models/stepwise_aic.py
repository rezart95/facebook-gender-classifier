"""The 2019 procedure as a model: median imputation, candidate columns, R's step() from null.

`fit` imputes medians from the fitting rows (decision 6: the R-faithful port otherwise stops at
the first move with rows_changed), keeps 2a's candidate columns on those rows (at most
`max_columns` of them, in catalogue order, for the light and smoke profiles) and runs the 2a
`stepwise()` from the null model, direction both, k = 2. Given `terms`, it only refits those
terms (the inner loop's threshold search). Unweighted, like the 2019 model: no prior shift.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from fbgc_ml.glm.frame import fit_terms
from fbgc_ml.models.spec import ModelSpec, Params
from fbgc_ml.replication.design import candidate_columns
from fbgc_ml.replication.model_run import RESPONSE
from fbgc_ml.replication.scoring import predict_probability
from fbgc_ml.stepwise.step import StepResult, stepwise


def design(x: pd.DataFrame, columns: list[str], y: np.ndarray) -> pd.DataFrame:
    frame = x[columns].reset_index(drop=True).copy()
    frame[RESPONSE] = np.asarray(y, dtype=np.float64)
    return frame


class StepwiseAic:
    def __init__(self, terms: list[str] | None = None, max_columns: int | None = None) -> None:
        self.terms = terms
        self.max_columns = max_columns
        self.result_: StepResult | None = None

    def fit(self, x: pd.DataFrame, y: np.ndarray) -> StepwiseAic:
        self.medians_ = x.median()
        filled = x.fillna(self.medians_)
        if self.terms is not None:
            self.terms_ = list(self.terms)
            self.fit_ = fit_terms(design(filled, self.terms_, y), RESPONSE, self.terms_)
            self.candidates_ = self.terms_
            return self
        candidates, _ = candidate_columns(filled, np.ones(len(filled), dtype=bool))
        self.candidates_ = candidates[: self.max_columns] if self.max_columns else candidates
        self.result_ = stepwise(design(filled, self.candidates_, y), RESPONSE, self.candidates_)
        self.fit_ = self.result_.model.fit
        self.terms_ = list(self.result_.model.terms)
        return self

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        filled = x[self.terms_].fillna(self.medians_[self.terms_]).reset_index(drop=True)
        probability = predict_probability(self.fit_, filled).to_numpy()
        return np.column_stack([1.0 - probability, probability])


def build(params: Params, seed: int) -> StepwiseAic:
    del seed  # step() is deterministic
    return StepwiseAic(terms=params.get("terms"), max_columns=params.get("max_columns"))


def diagnostics(model: Any) -> dict[str, float]:
    out = {
        "n_features": float(len(model.candidates_)),
        "terms": float(len(model.terms_)),
        "glm_not_converged": float(not model.fit_.converged),
    }
    if model.result_ is not None:
        out["step_rows_changed"] = float(model.result_.stopped == "rows_changed")
        out["step_max_steps"] = float(model.result_.stopped == "max_steps")
    return out


def frozen(model: Any) -> Params:
    return {"terms": list(model.terms_)}


def stepwise_spec(max_columns: int | None) -> ModelSpec:
    grid: tuple[Params, ...] = ({"max_columns": max_columns},)
    return ModelSpec("stepwise_aic", grid, False, build, diagnostics, frozen)
