"""Bootstrap stepwise: selections per resample, frequencies and stability metrics."""

import math

from fbgc_ml.stability.bootstrap import Selection, bootstrap_selections
from fbgc_ml.stability.frequencies import frequency_table, stability_metrics


def test_resamples_are_repeatable_and_independent_of_workers(planted) -> None:
    x, y = planted
    full, one = bootstrap_selections(x, y, 3, None, jobs=1)
    _, two = bootstrap_selections(x, y, 3, None, jobs=2)
    assert one == two and len(one) == 3
    assert {"f_0", "f_1"} <= set(full.terms)
    assert all(s.stopped in {"best", "aic_not_improved"} for s in one)


def test_frequencies_and_metrics_on_invented_selections() -> None:
    full = Selection({"a": 1.0, "b": -1.0}, "best", 3)
    picks = [
        Selection({"a": 1.0, "b": -1.0}, "best", 3),
        Selection({"a": 2.0}, "best", 3),
        Selection({"a": -1.0, "c": 0.3}, "aic_not_improved", 3),
        Selection({"a": 1.0, "b": -2.0}, "best", 3),
    ]
    table = frequency_table(picks, ["a", "b", "c"]).set_index(["feature_key", "measure"])
    assert table.loc[("a", "step_freq"), "value"] == 1.0
    assert table.loc[("a", "step_positive_share"), "value"] == 0.75
    assert table.loc[("b", "step_positive_share"), "value"] == 0.0
    metrics = stability_metrics(full, picks, {"thesis.a": "a", "thesis.z": ""})
    assert metrics["reproduces_full_selection"] == 2.0
    assert metrics["stop.best"] == 3.0 and metrics["stop.aic_not_improved"] == 1.0
    assert metrics["size.median"] == 2.0 and metrics["bootstrap.count"] == 4.0
    assert metrics["thesis_term.thesis.a"] == 1.0 and metrics["thesis_term.thesis.z"] == 0.0


def test_zero_bootstraps_give_empty_counts_and_nan_shares(planted) -> None:
    x, y = planted
    full, none = bootstrap_selections(x, y, 0, None, jobs=1)
    assert none == [] and full.terms
    table = frequency_table(none, ["f_0", "f_1"])
    assert len(table) == 4 and table["value"].isna().all()
    metrics = stability_metrics(full, none, {"thesis.a": "f_0"})
    assert metrics["bootstrap.count"] == 0.0 and metrics["reproduces_full_selection"] == 0.0
    assert math.isnan(metrics["size.mean"]) and math.isnan(metrics["thesis_term.thesis.a"])
