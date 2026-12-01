"""Spearman correlations with pairwise complete observations, as R's cor(use = "pairwise").

For each pair, the rows where both values are observed are ranked afresh (stats cor.R, "the
hard case"), then correlated. One row per unordered pair (a before b in column order), with n.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def spearman_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [str(column) for column in frame.columns]
    values = frame.to_numpy(dtype=float)
    rows = []
    for i, a in enumerate(columns):
        for j in range(i + 1, len(columns)):
            ok = ~np.isnan(values[:, i]) & ~np.isnan(values[:, j])
            n = int(ok.sum())
            rho = np.nan
            if n >= 2:
                x, y = rankdata(values[ok, i]), rankdata(values[ok, j])
                if np.ptp(x) > 0 and np.ptp(y) > 0:
                    rho = float(np.corrcoef(x, y)[0, 1])
            rows.append({"a": a, "b": columns[j], "rho": rho, "n": n})
    return pd.DataFrame(rows, columns=["a", "b", "rho", "n"])
