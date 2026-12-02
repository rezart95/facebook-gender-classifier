"""Generated frames for the 2026 model's tests: a planted signal and pure noise (no real data).

Column names are catalogue-like snake_case keys; y is 1 for M (about a quarter of the rows).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

ROWS = 160


def labels(rng: np.random.Generator, rows: int = ROWS) -> np.ndarray:
    y = np.zeros(rows, dtype=np.int64)
    y[rng.choice(rows, rows // 4, replace=False)] = 1
    return y


@pytest.fixture
def planted() -> tuple[pd.DataFrame, np.ndarray]:
    """Two strong features, one with missing values, and four noise columns."""
    rng = np.random.default_rng(11)
    y = labels(rng)
    x = pd.DataFrame(rng.normal(size=(ROWS, 6)), columns=[f"f_{i}" for i in range(6)])
    x["f_0"] += 2.0 * y
    x["f_1"] -= 1.5 * y
    x.loc[rng.choice(ROWS, 12, replace=False), "f_2"] = np.nan
    return x, y


@pytest.fixture
def noise() -> tuple[pd.DataFrame, np.ndarray]:
    """As many columns as rows, none related to the label."""
    rng = np.random.default_rng(12)
    y = labels(rng)
    x = pd.DataFrame(rng.normal(size=(ROWS, ROWS)), columns=[f"n_{i}" for i in range(ROWS)])
    return x, y
