"""One feature's distribution per gender and overall, on shared histogram edges (in process).

`log` keeps values > 0 and `sqrt` values >= 0, as the live group test does; the rest are
counted as dropped. Quartiles use numpy's default (R's type 7). With `include_values`, the
observed values per group are returned too (the site's KDE input).
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd

from fbgc_api.compute.group_test import transformed

GROUPS = ("all", "F", "M")


def summary(values: np.ndarray, missing: int) -> dict[str, Any]:
    if not len(values):
        empty = dict.fromkeys(("mean", "sd", "min", "q1", "median", "q3", "max"))
        return {"n": 0, "n_missing": missing, **empty}
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    return {
        "n": len(values),
        "n_missing": missing,
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)) if len(values) > 1 else None,
        "min": float(values.min()),
        "q1": float(q1),
        "median": float(median),
        "q3": float(q3),
        "max": float(values.max()),
    }


def shared_edges(values: np.ndarray, bins: int) -> list[float]:
    if not len(values):
        return []
    edges = cast(np.ndarray, np.histogram_bin_edges(values, bins=bins))  # numpy-stubs: Optional
    return [float(edge) for edge in edges]


def distribution(
    values: pd.Series, gender: pd.Series, transform: str, bins: int, include_values: bool
) -> dict[str, Any]:
    """`values` and `gender` share the pid index (every participant)."""
    observed = values.dropna()
    kept = transformed(observed, transform)
    edges = shared_edges(kept.to_numpy(dtype=float), bins)
    groups = {}
    for group in GROUPS:
        members = gender.index if group == "all" else gender.index[gender == group]
        own = kept[kept.index.isin(members)].to_numpy(dtype=float)
        missing = int(values.loc[members].isna().sum())
        counts = np.histogram(own, bins=cast(Any, edges))[0].tolist() if edges else []
        groups[group] = {
            "summary": summary(own, missing),
            "histogram": {"edges": edges, "counts": counts},
            "values": [float(value) for value in own] if include_values else None,
        }
    return {"transform": transform, "n_dropped": len(observed) - len(kept), "groups": groups}
