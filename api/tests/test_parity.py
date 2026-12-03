"""Live computations equal the stored results (spec §1): group tests, thresholds, the logit.

- group-test (auto, none) equals the stored `group_tests` row of every testable feature; a feature
  the 2a table tested with one group constant is refused live (`not_testable`, Task 3's guard);
- threshold equals every stored `model_thresholds` row, counts summed over repeats (2b);
- logit on the 2019 training rows with the replication's terms equals its coefficients to 1e-9.
"""

import numpy as np
import pandas as pd
import pytest

from fbgc_api.compute.data import ComputeData
from fbgc_api.compute.jobs import group_test, logit, threshold
from fbgc_api.compute.refusal import ComputeRefusalError
from fbgc_api.snapshot.compute_view import compute_data
from fbgc_api.snapshot.model import Snapshot
from fbgc_ml.glm.frame import INTERCEPT
from fbgc_ml.stats.effects import RESAMPLES

STATS = ("g", "g_lo", "g_hi", "rb", "rb_lo", "rb_hi")


@pytest.fixture(scope="module")
def data(snapshot: Snapshot) -> ComputeData:
    return compute_data(snapshot)


def stored(snapshot: Snapshot, kind: str, table: str) -> list[tuple[str, pd.DataFrame]]:
    return [
        (run_id, run.tables[table])
        for run_id, run in snapshot.runs.items()
        if (kind == "*" or run.row["kind"] == kind) and table in run.tables
    ]


def a_group_is_constant(data: ComputeData, key: str) -> bool:
    values, label = data.frame[key], data.label()
    observed = values[values.notna() & label.notna()]
    return bool(observed.groupby(label.loc[observed.index]).nunique().min() < 2)


def payload(key: str) -> dict[str, object]:
    return {"feature": key, "transform": "none", "test": "auto", "resamples": RESAMPLES}


def test_group_tests_match_the_stored_rows(snapshot: Snapshot, data: ComputeData) -> None:
    [(_, table)] = stored(snapshot, "group_tests", "group_tests")
    tested = table[(table["then_test"] != "skipped") & (table[["n_f", "n_m"]].min(axis=1) >= 3)]
    constant = tested["feature_key"].map(lambda key: a_group_is_constant(data, key))
    testable = tested[~constant]
    assert len(testable) > 500
    for key in tested.loc[constant, "feature_key"]:  # the API refuses these on purpose
        with pytest.raises(ComputeRefusalError) as refused:
            group_test(data, payload(key))
        assert refused.value.code == "not_testable", key
    for row in testable.itertuples(index=False):
        live = group_test(data, payload(row.feature_key))
        assert (live["n_f"], live["n_m"]) == (row.n_f, row.n_m), row.feature_key
        assert live["result"]["test"] == row.then_test, row.feature_key
        assert live["result"]["statistic"] == pytest.approx(row.then_stat, rel=1e-12)
        assert live["result"]["p_value"] == pytest.approx(row.then_p, rel=1e-12, abs=1e-300)
        assert live["p_mann_whitney"] == pytest.approx(row.p_mw, rel=1e-12, abs=1e-300)
        for name in STATS:
            assert live["effects"][name] == pytest.approx(getattr(row, name), rel=1e-12)


def test_thresholds_match_every_stored_row(
    snapshot: Snapshot, data: ComputeData, nested_run_id: str
) -> None:
    runs = stored(snapshot, "*", "thresholds")
    assert nested_run_id in {run_id for run_id, _ in runs}
    for run_id, table in runs:
        for row in table.itertuples(index=False):
            live = threshold(data, {"run_id": run_id, "threshold": round(row.threshold, 3)})
            expected = {"tp": row.tp, "fp": row.fp, "tn": row.tn, "fn": row.fn}
            assert live["confusion"] == expected, (run_id, row.threshold)


def test_logit_matches_the_replication_coefficients(snapshot: Snapshot, data: ComputeData) -> None:
    [(_, table)] = stored(snapshot, "replication", "coefficients")
    terms = [str(key) for key in table["feature_key"] if key != INTERCEPT]
    live = logit(data, {"features": terms, "rows": "train_2019", "cv_folds": 0})
    assert [c["term"] for c in live["coefficients"]] == list(table["feature_key"])
    for name, column in (("estimate", "estimate"), ("std_error", "std_error"), ("z", "stat")):
        np.testing.assert_allclose(
            [c[name] for c in live["coefficients"]],
            table[column].to_numpy(dtype=float),
            rtol=1e-9,
            atol=0,
            equal_nan=True,
        )
