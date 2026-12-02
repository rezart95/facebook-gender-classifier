"""What the bootstrap selections say: inclusion frequencies and how stable the model was.

Metrics: B, the count per stop reason, the model size (mean, median, 2.5/97.5%), the inclusion
frequency of each of the thesis's eight terms (by 2019 name; 0 when the term is not a column)
and how many resamples reproduce the full-data selection exactly. With no resamples the
frequencies, sizes and thesis shares are NaN (there is nothing to average) and counts are 0.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from fbgc_ml.explain.importance import rows, selection_rows
from fbgc_ml.stability.bootstrap import Selection

NAN = float("nan")


def frequency_table(selections: Sequence[Selection], keys: Sequence[str]) -> pd.DataFrame:
    if not selections:
        empty = np.full(len(keys), NAN)
        return pd.concat(
            [rows("step_freq", keys, empty), rows("step_positive_share", keys, empty)],
            ignore_index=True,
        )
    return selection_rows([s.terms for s in selections], keys)


def stability_metrics(
    full: Selection, selections: Sequence[Selection], thesis: Mapping[str, str]
) -> dict[str, float]:
    """`thesis` maps each thesis term's 2019 name to its column in this run."""
    count = len(selections)
    sizes = np.array([len(s.terms) for s in selections], dtype=np.float64)
    out: dict[str, float] = {
        "bootstrap.count": float(count),
        "full.terms": float(len(full.terms)),
        "full.candidates": float(full.candidates),
        "size.mean": float(sizes.mean()) if count else NAN,
        "size.median": float(np.median(sizes)) if count else NAN,
        "size.p025": float(np.percentile(sizes, 2.5)) if count else NAN,
        "size.p975": float(np.percentile(sizes, 97.5)) if count else NAN,
        "reproduces_full_selection": float(
            sum(set(s.terms) == set(full.terms) for s in selections)
        ),
    }
    for reason, n in sorted(Counter(s.stopped for s in selections).items()):
        out[f"stop.{reason}"] = float(n)
    for legacy, column in thesis.items():
        hits = sum(column in s.terms for s in selections)
        out[f"thesis_term.{legacy}"] = hits / count if count else NAN
    return out
