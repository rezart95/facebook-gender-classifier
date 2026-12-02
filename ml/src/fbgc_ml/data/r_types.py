"""R column types as pyreadr delivers them, and R's `is.numeric()`.

pyreadr reads an R integer column that holds an NA as dtype `object` (Python ints plus NaN), and
an R logical column with an NA the same way (bools plus NaN). `is.numeric()` is TRUE for the
first and FALSE for the second, so only the first is turned into float64.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


def is_integer_with_na(column: pd.Series) -> bool:
    """An object column whose non-null values (at least one) are all integers, not bools."""
    if column.dtype != object:
        return False
    values = column.dropna().tolist()
    return bool(values) and all(
        isinstance(v, int | np.integer) and not isinstance(v, bool) for v in values
    )


def integers_as_float(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [c for c in frame.columns if is_integer_with_na(frame[c])]
    return frame.astype(dict.fromkeys(columns, "float64")) if columns else frame


def is_r_numeric(column: pd.Series) -> bool:
    """R's is.numeric(): integer or double, not logical, factor or text."""
    return is_numeric_dtype(column) and not is_bool_dtype(column)
