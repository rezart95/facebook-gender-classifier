"""Generated frames for the 2026 model's tests: a planted signal and pure noise (no real data).

Column names are catalogue-like snake_case keys; y is 1 for M (about a quarter of the rows).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from fbgc_ml.models.gbm import LIGHTGBM
from fbgc_ml.models.logit_enet import LOGIT_ENET
from fbgc_ml.models.spec import ModelSpec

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


@pytest.fixture
def small_logit() -> ModelSpec:
    return replace(LOGIT_ENET, grid=({"C": 0.1, "l1_ratio": 1.0}, {"C": 1.0, "l1_ratio": 0.5}))


@pytest.fixture
def small_gbm() -> ModelSpec:
    point = {"num_leaves": 4, "min_child_samples": 10, "n_estimators": 50}
    return replace(LIGHTGBM, grid=(point, {**point, "n_estimators": 100}))
