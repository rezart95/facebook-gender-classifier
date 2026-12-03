"""The results schema after 2b: repeat columns and the three new tables."""

import pandas as pd
import pytest

from fbgc_ml.results.schema import TABLES, ResultsError, check_table, conform


def test_repeat_sits_before_fold() -> None:
    assert list(TABLES["metrics"]) == ["metric", "repeat", "fold", "value"]
    assert list(TABLES["predictions"]) == ["pid", "repeat", "fold", "probability"]
    assert TABLES["predictions"]["repeat"] == "int64"
    assert TABLES["metrics"]["repeat"] == "Int64"


def test_a_metrics_table_without_repeat_is_refused() -> None:
    with pytest.raises(ResultsError, match="missing columns"):
        conform("metrics", pd.DataFrame({"metric": ["a"], "fold": [None], "value": [1.0]}))


def test_the_new_tables_conform() -> None:
    frames = {
        "calibration": pd.DataFrame(
            {"bin": [0], "mean_predicted": [0.2], "observed": [0.25], "n": [36]}
        ),
        "importance": pd.DataFrame(
            {"feature_key": ["k"], "measure": ["coef_mean"], "value": [0.1], "lo": [None]}
        ).assign(hi=float("nan")),
        "permutation": pd.DataFrame({"permutation": [0], "metric": ["roc_auc"], "value": [0.5]}),
    }
    for name, frame in frames.items():
        check_table(name, conform(name, frame))
