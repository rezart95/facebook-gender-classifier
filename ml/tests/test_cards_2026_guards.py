"""The 2026 section fails closed: source-gated prose, the means note, glm_errors.

A metric with an n_finite row is covered in test_cards_undefined.py.
"""

from dataclasses import replace
from pathlib import Path

import pytest

from fbgc_ml.cards.build import render_cards, template
from fbgc_ml.cards.placeholders import CardError
from fbgc_ml.cards.resolver import CardSources, load_facts
from fbgc_ml.cards.runs import Run, load_runs, unavailable_aliases
from fbgc_ml.data.analysis import load_synthetic
from fbgc_ml.modern.permutation_run import PERMUTED_MODELS

REPO = Path(__file__).resolve().parents[2]
LIGHT = "one result, not an ablation"
TOY = "an invented toy value"


def sources(source: str, **extra: Run | None) -> CardSources:
    """Synthetic data and runs; a private source gets invented 2019 runs, no n/a aliases and
    an invented toy value for every fact the owner has not supplied (a null stops it)."""
    data = load_synthetic(REPO / "data" / "synthetic")
    runs = load_runs("synthetic", REPO / "data" / "results")
    facts = load_facts()
    if source == "private":
        runs["replication_2019"] = runs["replication_2026"]
        runs["stability_2019"] = runs["stability_2026"]
        facts = {key: supplied(entry) for key, entry in facts.items()}
    runs.update(extra)
    unavailable = unavailable_aliases("synthetic") if source == "synthetic" else frozenset()
    return CardSources(source, runs, facts, data.participants, data.catalogue, unavailable)


def supplied(entry: dict) -> dict:
    return {**entry, "value": TOY if entry["value"] is None else entry["value"]}


def with_metrics(source: str, alias: str, **metrics: float) -> CardSources:
    run = sources(source).runs[alias]
    assert run is not None
    changed = replace(run, metrics={**run.metrics, **metrics})
    both = (
        {alias: changed, "stability_2019": changed}
        if alias == "stability_2026"
        else {alias: changed}
    )
    return sources(source, **(both if source == "private" else {alias: changed}))


def test_the_light_profile_sentence_is_synthetic_only() -> None:
    synthetic = render_cards(sources("synthetic"))["model-card.md"]
    private_with_glm = with_metrics("private", "stability_2026", glm_errors=0.0)
    private = render_cards(private_with_glm)["model-card.md"]
    assert LIGHT in synthetic and "In the light profile" in synthetic
    assert LIGHT not in private and "light profile" not in private
    assert "pending 2b" not in private and "synthetic-only" not in synthetic + private
    assert "## The 2026 model" in private  # the rest of the section is still there


def test_the_card_says_values_are_means_and_the_range_is_percentiles() -> None:
    text = template("model-card.md")
    assert "means across the cross-validation repetitions" in text
    assert "`p025`" in text and "`p975`" in text and "not a confidence" in text


def test_a_metric_with_an_n_finite_row_is_stated_not_averaged() -> None:
    """Was a refusal; now the cell states how many repetitions were undefined (synthetic R=3)."""
    toy = with_metrics("synthetic", "cv_logit_enet_all", **{"roc_auc.n_finite": 2.0})
    for name in ("roc_auc.mean", "roc_auc.p975"):
        found = toy.metric("cv_logit_enet_all", name, "f3")
        assert found.text == "undefined in 1 of 3 repetitions"
        assert "`roc_auc.n_finite`" in found.note and "`params.repetitions`" in found.note
    assert toy.metric("cv_logit_enet_all", "pr_auc.mean", "f3").text  # another metric is fine
    assert "| undefined in 1 of 3 repetitions[^" in render_cards(toy)["model-card.md"]
    inconsistent = with_metrics("synthetic", "cv_logit_enet_all", **{"roc_auc.n_finite": 3.0})
    with pytest.raises(CardError, match=r"roc_auc\.n_finite"):  # R of R finite: no row is due
        render_cards(inconsistent)


def without_glm_errors(source: str) -> CardSources:
    run = sources(source).runs["stability_2026"]
    assert run is not None
    metrics = {name: value for name, value in run.metrics.items() if name != "glm_errors"}
    changed = replace(run, metrics=metrics)
    return sources(source, stability_2026=changed, stability_2019=changed)


def test_a_missing_glm_errors_row_counts_as_zero_in_the_synthetic_render_only() -> None:
    found = without_glm_errors("synthetic").metric("stability_2026", "glm_errors", None)
    assert found.text == "0" and "no `glm_errors` row" in found.note
    with pytest.raises(CardError, match="glm_errors"):
        without_glm_errors("private").metric("stability_2026", "glm_errors", None)
    with pytest.raises(CardError, match="glm_errors"):
        render_cards(without_glm_errors("private"))


def test_the_glm_errors_count_is_shown_next_to_the_reproduced_count() -> None:
    for source in ("synthetic", "private"):
        toy = with_metrics(source, "stability_2026", glm_errors=3.0)
        assert toy.metric("stability_2026", "glm_errors", None).text == "3"
        row = next(
            line
            for line in render_cards(toy)["model-card.md"].splitlines()
            if line.startswith("| 2026 features")
        )
        assert row.count("|") == 6 and "| 3[^" in row


def test_the_permutation_cell_and_sentence_match_the_models_2b_permutes() -> None:
    """If this fails, 2b permutes another model: update the "not run" cell of the stepwise row
    and the sentence "2b runs the permutation test only for ..." in templates/model-card.md."""
    assert {"logit_enet", "lightgbm"} == PERMUTED_MODELS
