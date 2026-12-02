"""The cards fail closed: no run confusion cells, no private render without runs, clean exits."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from fbgc_ml.cards.build import CARDS, render_cards, template
from fbgc_ml.cards.placeholders import CardError, placeholders
from fbgc_ml.cards.resolver import CardSources, load_facts
from fbgc_ml.cards.runs import load_runs, unavailable_aliases
from fbgc_ml.cards.sources_2026 import is_participant_count
from fbgc_ml.data.analysis import load_synthetic
from fbgc_pipeline.cli import app

REPO = Path(__file__).resolve().parents[2]


def sources(source: str, runs: dict | None = None) -> CardSources:
    data = load_synthetic(REPO / "data" / "synthetic")
    runs = runs if runs is not None else load_runs("synthetic", REPO / "data" / "results")
    unavailable = unavailable_aliases("synthetic") if source == "synthetic" else frozenset()
    return CardSources(source, runs, load_facts(), data.participants, data.catalogue, unavailable)


def test_no_template_cites_a_confusion_cell_of_a_run() -> None:
    for name in CARDS:
        for p in placeholders(template(name)):
            if p.source in ("metric", "m2026", "agree"):
                metric = p.argument.split(":")[1]
                assert not (is_participant_count(metric) and "_at_" in metric), (name, p.text)


def test_the_rerun_is_shown_as_accuracy_and_a_verdict() -> None:
    model = render_cards(sources("synthetic"))["model-card.md"]
    assert "Tuned-threshold accuracy reproduced" in model
    assert "tp_at_" not in model
    row = next(line for line in model.splitlines() if line.startswith("| Null AIC reproduced"))
    assert row.count("yes") + row.count("no") + row.count("n/a in the synthetic") >= 2


def test_a_private_render_without_its_runs_is_refused() -> None:
    runs = {alias: None for alias in load_runs("synthetic", REPO / "data" / "results")}
    with pytest.raises(CardError, match="no results folder"):
        render_cards(sources("private", runs))


def test_a_card_error_is_a_clean_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fbgc_ml.cards import build

    monkeypatch.setattr(build, "template", lambda name: "an unknown fact {{fact:nope}}")
    args = ["ml", "cards", "--source", "synthetic", "--out", str(tmp_path / "out")]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1
    assert result.output == "refusing to render the cards: facts.yaml has no entry 'nope'\n"
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert not (tmp_path / "out").exists()


def test_the_flaws_table_measures_estimate_and_standard_error_not_their_ratio() -> None:
    model = render_cards(sources("synthetic"))["model-card.md"]
    template_text = template("model-card.md")
    assert "max_abs_z" not in template_text and "estimate / SE" not in template_text
    assert "| Largest \\|estimate\\| | 1633.6[^" in model
    assert "| Largest standard error | 481.7[^" in model
    assert "an estimate that large is a sign that the fit" in model
    assert "a labelling fact, not measured" in model


def test_the_label_date_is_the_same_in_all_three_cards() -> None:
    for name in CARDS:
        text = template(name)
        assert "2015-2017 exports" in text, name
        assert "from 2015" not in text and "in 2015:" not in text, name
