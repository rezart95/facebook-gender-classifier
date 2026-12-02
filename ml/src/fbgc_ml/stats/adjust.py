"""Multiple-testing adjustments as R's p.adjust: Holm and Benjamini-Hochberg.

Missing p values stay missing and do not count towards n, as in p.adjust.
"""

from __future__ import annotations

import numpy as np


def _present(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(p, dtype=float)
    return values, ~np.isnan(values)


def holm(p: np.ndarray) -> np.ndarray:
    values, ok = _present(p)
    out = np.full(len(values), np.nan)
    q = values[ok]
    n = len(q)
    order = np.argsort(q, kind="stable")
    adjusted = np.minimum(1.0, np.maximum.accumulate((n - np.arange(n)) * q[order]))
    result = np.empty(n)
    result[order] = adjusted
    out[ok] = result
    return out


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    values, ok = _present(p)
    out = np.full(len(values), np.nan)
    q = values[ok]
    n = len(q)
    order = np.argsort(-q, kind="stable")  # decreasing, as order(p, decreasing = TRUE)
    rank = np.arange(n, 0, -1)
    adjusted = np.minimum(1.0, np.minimum.accumulate(n / rank * q[order]))
    result = np.empty(n)
    result[order] = adjusted
    out[ok] = result
    return out
