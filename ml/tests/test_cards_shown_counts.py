"""What the model card shows beside its numbers: no recoverable people count, and the resampling.

A share of training rows times `model.n_used` is a count of people, so the share of rows fitted
near zero or one is shown only as yes or no. The 2026 table states, from run.json and the
metrics, how many repetitions and permutations stand behind its means and its p values.
"""

from dataclasses import replace
from pathlib import Path

import pytest

from fbgc_ml.cards.build import render_cards, template
from fbgc_ml.cards.placeholders import CardError, format_value, placeholders
from fbgc_ml.cards.resolver import CardSources, load_facts
from fbgc_ml.cards.runs import load_runs, unavailable_aliases
from fbgc_ml.data.analysis import load_synthetic

REPO = Path(__file__).resolve().parents[2]
SHARE = "separation.share_fitted_extreme"


def sources(source: str = "synthetic") -> CardSources:
    data = load_synthetic(REPO / "data" / "synthetic")
    runs = load_runs("synthetic", REPO / "data" / "results")
    unavailable = unavailable_aliases("synthetic") if source == "synthetic" else frozenset()
    return CardSources(source, runs, load_facts(), data.participants, data.catalogue, unavailable)


def resolve(card: CardSources, text: str) -> tuple[str, str]:
    resolved = card.resolve(placeholders(text)[0])
    return resolved.text, resolved.note


@pytest.fixture(scope="module")
def model_card() -> str:
    return render_cards(sources())["model-card.md"]


def test_yesno_says_whether_a_value_is_above_zero() -> None:
    assert format_value(0.019455, "yesno") == "yes"
    assert format_value(1.0, "yesno") == "yes"
    assert format_value(0.0, "yesno") == "no"
    for bad in (-0.5, float("nan")):
        with pytest.raises(CardError):
            format_value(bad, "yesno")
    with pytest.raises(CardError, match="cannot take the number format"):
        format_value("text", "yesno")


def test_the_share_fitted_extreme_is_only_ever_a_yes_or_no() -> None:
    card = sources()
    assert resolve(card, "{{metric:replication_2026:" + SHARE + "|yesno}}")[0] == "yes"
    for fmt in ("", "|pct1", "|f6"):
        with pytest.raises(CardError, match="only as yes or no"):
            resolve(card, "{{metric:replication_2026:" + SHARE + fmt + "}}")


def test_the_model_card_prints_no_share_times_n_used(model_card: str) -> None:
    run = sources().runs["replication_2026"]
    assert run is not None
    share = run.metrics[SHARE]
    assert f"{share * 100:.1f}%" not in model_card
    assert f"metric `{SHARE}` (shown only as whether it is above zero)" in model_card
    row = next(line for line in model_card.splitlines() if "fitted within" in line)
    cells = [cell.strip() for cell in row.strip("|").split("|")][1:]
    assert cells[0] == "-" and cells[1].startswith("n/a") and cells[2].startswith("yes[^")
    cited = [p for p in placeholders(template("model-card.md")) if SHARE in p.argument]
    assert cited and all(p.fmt == "yesno" for p in cited)


def test_a_run_param_is_read_from_run_json_and_cited() -> None:
    card = sources()
    run = card.runs["cv_logit_enet_all"]
    assert run is not None
    text, note = resolve(card, "{{param:cv_logit_enet_all:repetitions}}")
    assert text == str(run.record["params"]["repetitions"])
    assert note == f"run `{run.record['run_id']}`, run.json `params.repetitions`"


def test_only_listed_whole_number_params_are_shown() -> None:
    card = sources()
    for name in ("population", "seed_base", "n_features"):
        with pytest.raises(CardError, match="not a parameter the cards show"):
            resolve(card, f"{{{{param:cv_logit_enet_all:{name}}}}}")
    run = card.runs["cv_logit_enet_all"]
    assert run is not None
    odd = replace(run, record={**run.record, "params": {"repetitions": 2.5}})
    odd_card = replace(card, runs={**card.runs, "cv_logit_enet_all": odd})
    with pytest.raises(CardError, match="not a whole number"):
        resolve(odd_card, "{{param:cv_logit_enet_all:repetitions}}")


def test_a_missing_run_is_pending_only_in_a_synthetic_render() -> None:
    synthetic = replace(sources(), runs={**sources().runs, "cv_lightgbm_all": None})
    assert resolve(synthetic, "{{param:cv_lightgbm_all:repetitions}}")[0] == "pending 2b"
    private = replace(synthetic, source="private", unavailable=frozenset())
    with pytest.raises(CardError, match="no results folder for cv_lightgbm_all"):
        resolve(private, "{{param:cv_lightgbm_all:repetitions}}")
    with pytest.raises(CardError, match="runs.yaml has no alias"):
        resolve(synthetic, "{{param:cv_nothing:repetitions}}")


def test_the_2026_table_shows_repetitions_and_permutations(model_card: str) -> None:
    card = sources()
    header = next(line for line in model_card.splitlines() if "| ROC-AUC (spread) |" in line)
    assert "Repetitions" in header and "Permutation p (permutations)" in header
    for model in ("logit_enet", "lightgbm"):
        run = card.runs[f"cv_{model}_all"]
        assert run is not None
        count = int(run.metrics["permutation.count"])
        reps = run.record["params"]["repetitions"]
        assert f"({count}[^" in model_card and f"| {reps}[^" in model_card
    assert "run.json `params.repetitions`" in model_card
    assert "metric `permutation.count`" in model_card
