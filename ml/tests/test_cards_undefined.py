"""A metric undefined in some repetitions (`<metric>.n_finite`) is stated, never averaged."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from fbgc_core.catalogue import default_catalogue
from fbgc_ml.cards.build import render_cards, template
from fbgc_ml.cards.placeholders import CardError, placeholders
from fbgc_ml.cards.resolver import CardSources, load_facts
from fbgc_ml.cards.runs import Run, load_runs, unavailable_aliases
from fbgc_ml.data.analysis import load_synthetic

REPO = Path(__file__).resolve().parents[2]
ALIAS = "cv_stepwise_aic_facebook"
RUN_ID = "2026-nested_cv-toy-0a1b2c3d"
RECORD = {"run_id": RUN_ID, "fingerprint": "f" * 64, "git_commit": "c" * 40}
INTERCEPT = "{{m2026:" + ALIAS + ":calibration_intercept|f2}}"
INTERCEPT_HI = "{{metric:" + ALIAS + ":calibration.intercept.p975|f3}}"
METRICS = {"roc_auc.mean": 0.71, "calibration.intercept.mean": 0.12}


def card(source: str, n_finite: float, params: dict | None = None) -> CardSources:
    record = {**RECORD, "params": {"repetitions": 10} if params is None else params}
    metrics = {**METRICS, "calibration.intercept.p975": 0.4}
    metrics["calibration.intercept.n_finite"] = n_finite
    people = pd.DataFrame(columns=["pid", "wave", "gender", "has_messages", "has_survey"])
    runs: dict[str, Run | None] = {ALIAS: Run(ALIAS, record, metrics)}
    return CardSources(source, runs, {}, people, default_catalogue())


def text(sources: CardSources, placeholder: str) -> tuple[str, str]:
    resolved = sources.resolve(placeholders(placeholder)[0])
    return resolved.text, resolved.note


@pytest.mark.parametrize("source", ["synthetic", "private"])
def test_some_undefined_repetitions_are_stated_with_both_counts_sourced(source: str) -> None:
    toy = card(source, 7.0)
    for cited in (INTERCEPT, INTERCEPT_HI):
        value, note = text(toy, cited)
        assert value == "undefined in 3 of 10 repetitions"
        assert f"run `{RUN_ID}`" in note and "`calibration.intercept.n_finite`" in note
        assert "`params.repetitions`" in note
    assert text(toy, "{{m2026:" + ALIAS + ":roc_auc|f3}}")[0] == "0.710"  # others are fine


@pytest.mark.parametrize("source", ["synthetic", "private"])
def test_a_metric_undefined_in_every_repetition_says_so(source: str) -> None:
    toy = card(source, 0.0)
    run = toy.runs[ALIAS]
    assert run is not None
    nan = {**run.metrics, "calibration.intercept.mean": float("nan")}  # as 2b writes it
    value, note = text(replace(toy, runs={ALIAS: replace(run, metrics=nan)}), INTERCEPT)
    assert value == "undefined in every repetition"
    assert "`calibration.intercept.n_finite`" in note and "`params.repetitions`" in note


@pytest.mark.parametrize("n_finite", [10.0, 12.0, -1.0, 6.5, float("nan")])
def test_an_n_finite_the_run_cannot_have_is_refused(n_finite: float) -> None:
    with pytest.raises(CardError, match=r"calibration\.intercept\.n_finite"):
        text(card("private", n_finite), INTERCEPT)


@pytest.mark.parametrize("params", [{}, {"repetitions": 10.5}, {"repetitions": True}])
def test_without_a_whole_repetitions_parameter_the_cell_is_refused(params: dict) -> None:
    with pytest.raises(CardError, match=r"params\.repetitions"):
        text(card("private", 7.0, params), INTERCEPT)


def test_an_undefined_metric_is_never_compared_with_the_thesis() -> None:
    agree = "{{agree:" + ALIAS + ":calibration.intercept.mean:thesis:NULL_AIC:4}}"
    with pytest.raises(CardError, match=r"calibration\.intercept\.n_finite"):
        text(card("synthetic", 7.0), agree)


def test_a_cited_n_finite_row_is_its_own_number_not_refused_by_its_guard() -> None:
    cited = "{{metric:" + ALIAS + ":calibration.intercept.n_finite}}"
    value, note = text(card("private", 7.0), cited)
    assert value == "7" and note == f"run `{RUN_ID}`, metric `calibration.intercept.n_finite`"


def full(source: str) -> CardSources:
    """The synthetic runs; a private source gets invented 2019 runs and supplied toy facts."""
    data = load_synthetic(REPO / "data" / "synthetic")
    runs = load_runs("synthetic", REPO / "data" / "results")
    run = runs["cv_stepwise_aic_all"]
    assert run is not None
    runs["cv_stepwise_aic_all"] = replace(
        run, metrics={**run.metrics, "calibration.slope.n_finite": 2.0}
    )
    facts = load_facts()
    unavailable = unavailable_aliases("synthetic")
    if source == "private":
        stability = runs["stability_2026"]
        assert stability is not None
        stability = replace(stability, metrics={**stability.metrics, "glm_errors": 0.0})
        runs.update(replication_2019=runs["replication_2026"], stability_2026=stability)
        runs["stability_2019"] = stability
        for entry in facts.values():  # a fresh dict per load: an invented value for each null
            entry["value"] = "an invented toy value" if entry["value"] is None else entry["value"]
        unavailable = frozenset()
    return CardSources(source, runs, facts, data.participants, data.catalogue, unavailable)


@pytest.mark.parametrize("source", ["synthetic", "private"])
def test_the_model_card_states_the_undefined_cell_and_cites_it(source: str) -> None:
    model = render_cards(full(source))["model-card.md"]
    row = next(line for line in model.splitlines() if line.startswith("| Stepwise AIC | 3"))
    assert "| undefined in 1 of 3 repetitions[^" in row
    assert "metric `calibration.slope.n_finite` and run.json `params.repetitions`" in model


def test_the_template_explains_why_a_cell_can_read_undefined() -> None:
    text = template("model-card.md")
    assert "undefined in" in text and "repetitions" in text and "no mean" in text
