"""One replication-style run end to end on the fake 2019 bundle (invented data)."""

import numpy as np

from fbgc_ml.data.legacy_2019 import load_legacy_2019
from fbgc_ml.replication.design import r_split
from fbgc_ml.replication.model_run import metric_frame, replicate
from fbgc_ml.replication.thesis import (
    NULL_AIC,
    SCRIPT_START,
    SCRIPT_STEP_TERMS,
    THESIS_TERMS,
    matches,
    null_aic,
    training_males_from_null_aic,
)
from fbgc_ml.rsample.sample import SampleKind


def test_a_run_produces_every_table_and_metric(legacy_bundle) -> None:
    merged = load_legacy_2019(legacy_bundle.features, legacy_bundle.scales, legacy_bundle.info)
    split = r_split(len(merged.table), SampleKind.REJECTION)
    outcome = replicate(merged.table, merged.label, split, THESIS_TERMS, SCRIPT_START)
    assert set(outcome.tables) == {"stepwise", "coefficients", "thresholds"}
    assert outcome.tables["stepwise"]["action"].iloc[0] == "start"
    coefficients = outcome.tables["coefficients"]["feature_key"].tolist()
    assert coefficients == ["(Intercept)", *THESIS_TERMS]
    metrics = outcome.metrics
    assert metrics["data.train_rows"] == 254 and metrics["data.test_rows"] == 70
    assert metrics["model.thesis_terms_available"] == 8
    assert metrics["step_null.start_aic"] == outcome.tables["stepwise"]["aic"].iloc[0]
    assert {"step_null", "step_script"} <= set(outcome.paths)
    assert 0.0 <= metrics["test.accuracy_at_0.5"] <= 1.0
    assert metrics["test.n_scored"] == 70  # the invented features have no missing value
    assert "or01.msg_MFprops.femmine" in metrics
    assert outcome.probability is not None and len(outcome.probability) == 70


def test_the_null_aic_depends_only_on_the_training_labels(legacy_bundle) -> None:
    merged = load_legacy_2019(legacy_bundle.features, legacy_bundle.scales, legacy_bundle.info)
    split = r_split(len(merged.table), SampleKind.ROUNDING)
    outcome = replicate(merged.table, merged.label, split, THESIS_TERMS, SCRIPT_START)
    k = int(merged.label[split.train].sum())
    p = k / 254
    expected = 2 - 2 * (k * np.log(p) + (254 - k) * np.log(1 - p))
    assert np.isclose(outcome.metrics["step_null.start_aic"], expected)
    frame = metric_frame(outcome.metrics)
    assert list(frame.columns) == ["metric", "repeat", "fold", "value"]
    assert frame["fold"].isna().all() and frame["repeat"].isna().all()


def test_the_thesis_null_aic_means_48_males_among_254_training_rows() -> None:
    assert training_males_from_null_aic() == 48
    assert matches(null_aic(48), NULL_AIC, 4) and not matches(null_aic(47), NULL_AIC, 4)


def run_with(legacy_bundle, thesis_terms, script_start):
    merged = load_legacy_2019(legacy_bundle.features, legacy_bundle.scales, legacy_bundle.info)
    split = r_split(len(merged.table), SampleKind.REJECTION)
    return replicate(merged.table, merged.label, split, thesis_terms, script_start)


def test_the_script_path_says_whether_it_ran(legacy_bundle) -> None:
    ran = run_with(legacy_bundle, THESIS_TERMS, SCRIPT_START)
    assert ran.metrics["model.script_path_available"] == 1.0
    assert ran.metrics["model.script_terms_missing"] == 0.0
    skipped = run_with(legacy_bundle, THESIS_TERMS, (*SCRIPT_START[:4], "not_a_column"))
    assert skipped.metrics["model.script_path_available"] == 0.0
    assert skipped.metrics["model.script_terms_missing"] == 1.0
    assert "step_script" not in skipped.paths and "step_null" in skipped.paths


def test_thesis_terms_absent_from_the_data_are_counted_and_named(legacy_bundle) -> None:
    outcome = run_with(legacy_bundle, (*THESIS_TERMS[:7], "not_a_column"), SCRIPT_START)
    assert outcome.metrics["model.thesis_terms_available"] == 7
    assert outcome.metrics["model.thesis_terms_missing"] == 1
    assert outcome.thesis_missing == ["not_a_column"]
    assert run_with(legacy_bundle, THESIS_TERMS, SCRIPT_START).thesis_missing == []


def test_the_nine_term_model_is_refitted_and_scored(legacy_bundle) -> None:
    metrics = run_with(legacy_bundle, THESIS_TERMS, SCRIPT_START).metrics
    assert metrics["nine_term.available"] == 1.0 and metrics["nine_term.terms_missing"] == 0.0
    assert metrics["nine_term.n_used"] == 254 and metrics["nine_term.n_scored"] == 70
    cells = sum(metrics[f"nine_term.{key}_at_0.42"] for key in ("tp", "fp", "tn", "fn"))
    assert cells == 70 and np.isfinite(metrics["nine_term.aic"])
    assert 0.4 <= metrics["nine_term.tuned_2019_low"] <= metrics["nine_term.tuned_2019_high"]
    assert {"step_null.near_ties", "step_script.near_ties", "test.tuned_2019_low"} <= set(metrics)


def test_a_nine_term_model_with_a_missing_term_is_skipped(legacy_bundle) -> None:
    merged = load_legacy_2019(legacy_bundle.features, legacy_bundle.scales, legacy_bundle.info)
    split = r_split(len(merged.table), SampleKind.REJECTION)
    nine = (*SCRIPT_STEP_TERMS[:8], "not_a_column")
    outcome = replicate(merged.table, merged.label, split, THESIS_TERMS, SCRIPT_START, nine)
    assert outcome.metrics["nine_term.available"] == 0.0
    assert outcome.metrics["nine_term.terms_missing"] == 1.0
    assert "nine_term.aic" not in outcome.metrics
