"""The 2019 split and candidate columns (stepwise.R, after the merge).

- Split: `set.seed(50); idx = sample(1:nrow, 70)`; the 70 drawn rows are the test set.
- Columns: keep `is.numeric` columns (R: integer or double, not logical, factor or text),
  then drop the columns with `length(unique(x)) == 1` on the training rows, where R's
  `unique` counts NA as a value (an all-NA column is constant, one value plus NA is not).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from fbgc_ml.rsample.sample import SampleKind, r_sample

SPLIT_SEED = 50  # the thesis
TEST_SIZE = 70
SYNTHETIC_SPLIT_SEED = 50  # the same call on the synthetic rows


@dataclass(frozen=True)
class Split:
    test_positions: list[int]  # 1-based, in drawing order (R's idx)
    is_test: np.ndarray  # one bool per row

    @property
    def train(self) -> np.ndarray:
        return ~self.is_test


def r_split(n_rows: int, kind: SampleKind, seed: int = SPLIT_SEED, size: int = TEST_SIZE) -> Split:
    positions = r_sample(n_rows, size, seed, kind)
    is_test = np.zeros(n_rows, dtype=bool)
    is_test[np.array(positions) - 1] = True
    return Split(positions, is_test)


def numeric_columns(table: pd.DataFrame) -> list[str]:
    return [
        str(column)
        for column in table.columns
        if is_numeric_dtype(table[column]) and not is_bool_dtype(table[column])
    ]


def constant_columns(table: pd.DataFrame) -> list[str]:
    return [str(column) for column in table.columns if table[column].nunique(dropna=False) <= 1]


def candidate_columns(table: pd.DataFrame, train: np.ndarray) -> tuple[list[str], dict[str, int]]:
    """Numeric columns not constant on the training rows, in table order, plus counts."""
    numeric = numeric_columns(table)
    constant = set(constant_columns(table.loc[train, numeric]))
    kept = [column for column in numeric if column not in constant]
    counts = {
        "columns": table.shape[1],
        "non_numeric": table.shape[1] - len(numeric),
        "constant_on_training_rows": len(constant),
        "candidates": len(kept),
    }
    return kept, counts
