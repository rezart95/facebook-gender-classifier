"""A huge coefficient estimate gives an odds ratio of null, without an overflow RuntimeWarning."""

import warnings
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from fbgc_api.compute import logit
from fbgc_api.routes.runs import coefficients as coefficient_route
from fbgc_api.schemas.compute_results import Coefficient
from fbgc_api.snapshot.model import Snapshot


def test_a_stored_estimate_of_1000_is_served_with_a_null_odds_ratio(snapshot: Snapshot) -> None:
    run_id = next(r for r, run in snapshot.runs.items() if "coefficients" in run.tables)
    run = snapshot.runs[run_id]
    table = run.tables["coefficients"].copy()
    table.loc[table.index[0], "estimate"] = 1000.0
    table.loc[table.index[1], "estimate"] = -1000.0
    changed_run = replace(run, tables={**run.tables, "coefficients": table})
    changed = replace(snapshot, runs={**snapshot.runs, run_id: changed_run})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        items = coefficient_route(run_id, changed).items
    assert (items[0].estimate, items[0].odds_ratio) == (1000.0, None)
    assert (items[1].estimate, items[1].odds_ratio) == (-1000.0, 0.0)


def test_a_fitted_estimate_of_1000_has_a_null_odds_ratio(monkeypatch: pytest.MonkeyPatch) -> None:
    table = pd.DataFrame(
        {"estimate": [1000.0, 0.0], "std_error": [1.0] * 2, "stat": [1.0] * 2, "p_value": [0.5] * 2}
    )
    monkeypatch.setattr(logit, "coefficient_table", lambda fit: table)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rows = logit.coefficients(SimpleNamespace(names=["(Intercept)", "x"]))  # type: ignore[arg-type]
    assert rows[0]["odds_ratio"] == float("inf") and rows[1]["odds_ratio"] == 1.0
    served = [Coefficient.model_validate(row) for row in rows]
    assert served[0].odds_ratio is None
