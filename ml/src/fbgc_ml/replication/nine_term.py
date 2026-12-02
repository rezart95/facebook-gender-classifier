"""The script's nine-term model (`fit_step2` in stepwise.R), refitted directly on the training rows.

In stepwise.R the confusion at 0.5 (l.222), the threshold search on seq(0.4, 0.43, by = 0.001)
and the only 0.42 table (l.239) are on `fit_step2`, the nine terms step() reached from the
hand-built five-term model; the eight-term `fit_step22` of Fig. 3.1 got only the 0.5 table. These
metrics let the report compare those items with the model they came from.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from fbgc_ml.glm.frame import fit_terms
from fbgc_ml.replication.scoring import cut_metrics, predict_probability

PREFIX = "nine_term"


def nine_term_metrics(
    train: pd.DataFrame,
    test: pd.DataFrame,
    response: str,
    terms: Sequence[str],
    candidates: Sequence[str],
) -> dict[str, float]:
    """AIC, rows used and scored, the confusion at 0.5 and 0.42, the tuned range on the 2019
    grid; only `available` and `terms_missing` when a term is not a candidate column."""
    missing = [term for term in terms if term not in candidates]
    out = {
        f"{PREFIX}.available": float(not missing),
        f"{PREFIX}.terms_missing": float(len(missing)),
    }
    if missing:
        return out
    fit = fit_terms(train, response, terms)
    probability = predict_probability(fit, test)
    out.update(
        {
            f"{PREFIX}.aic": fit.aic,
            f"{PREFIX}.n_used": float(fit.n),
            f"{PREFIX}.n_scored": float(probability.notna().sum()),
        }
    )
    out.update(cut_metrics(PREFIX, test[response], probability))
    return out
