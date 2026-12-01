"""Effect sizes for M vs F, with 95% percentile bootstrap intervals.

- Hedges' g: (mean M - mean F) / pooled SD, times J = 1 - 3 / (4 (nM + nF) - 9).
- Rank-biserial r: 2 U_M / (nM nF) - 1, positive when M values tend to be larger.
Resampling is within each group (2,000 resamples). The generator for a feature is seeded by
(2026, CRC-32 of its key), so a feature's interval does not depend on the feature order.
"""

from __future__ import annotations

import zlib

import numpy as np
from scipy.stats import rankdata

BOOTSTRAP_SEED = 2026
RESAMPLES = 2000


def hedges_g(m: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Hedges' g along the last axis (works on one sample or a stack of resamples)."""
    n_m, n_f = m.shape[-1], f.shape[-1]
    pooled = ((n_m - 1) * m.var(axis=-1, ddof=1) + (n_f - 1) * f.var(axis=-1, ddof=1)) / (
        n_m + n_f - 2
    )
    correction = 1.0 - 3.0 / (4.0 * (n_m + n_f) - 9.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return correction * (m.mean(axis=-1) - f.mean(axis=-1)) / np.sqrt(pooled)


def rank_biserial(m: np.ndarray, f: np.ndarray) -> np.ndarray:
    n_m, n_f = m.shape[-1], f.shape[-1]
    ranks = rankdata(np.concatenate([m, f], axis=-1), axis=-1)
    u_m = ranks[..., :n_m].sum(axis=-1) - n_m * (n_m + 1) / 2.0
    return 2.0 * u_m / (n_m * n_f) - 1.0


def feature_rng(key: str) -> np.random.Generator:
    return np.random.default_rng([BOOTSTRAP_SEED, zlib.crc32(key.encode("utf-8"))])


def bootstrap_intervals(
    m: np.ndarray, f: np.ndarray, key: str, resamples: int = RESAMPLES
) -> dict[str, float]:
    """g and r with their 2.5% and 97.5% bootstrap percentiles."""
    rng = feature_rng(key)
    m_star = m[rng.integers(0, len(m), size=(resamples, len(m)))]
    f_star = f[rng.integers(0, len(f), size=(resamples, len(f)))]
    g_star, rb_star = hedges_g(m_star, f_star), rank_biserial(m_star, f_star)
    with np.errstate(invalid="ignore"):
        g_lo, g_hi = (np.nanpercentile(g_star, q) for q in (2.5, 97.5))
    rb_lo, rb_hi = (np.percentile(rb_star, q) for q in (2.5, 97.5))
    return {
        "g": float(hedges_g(m, f)),
        "g_lo": float(g_lo),
        "g_hi": float(g_hi),
        "rb": float(rank_biserial(m, f)),
        "rb_lo": float(rb_lo),
        "rb_hi": float(rb_hi),
    }
