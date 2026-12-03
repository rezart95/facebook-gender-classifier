"""`fbgc ml cards` on the synthetic results: three documents, deterministic, leak-free, current."""

import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from fbgc_ml.cards.build import CARDS, render_cards, template
from fbgc_ml.cards.placeholders import stray_digits
from fbgc_ml.cards.render import SYNTHETIC_BANNER
from fbgc_ml.cards.resolver import CardSources, load_facts
from fbgc_ml.cards.runs import load_runs, unavailable_aliases
from fbgc_ml.cards.safety import CODE_PATTERN, PID_PATTERN
from fbgc_ml.data.analysis import load_synthetic
from fbgc_pipeline.cli import app

REPO = Path(__file__).resolve().parents[2]
SECTIONS = {
    "model-card.md": [
        "## Model details",
        "## Intended use",
        "## The 2019 model as reported",
        "## The 2019 model reproduced",
        "## The 2026 model",
        "## Sources",
    ],
    "data-card.md": [
        "## Provenance",
        "## Consent",
        "## Privacy layers",
        "## Fields",
        "## The label",
        "## Counts",
        "## Known biases",
    ],
    "limitations-and-ethics.md": [
        "## The label is not gender",
        "## What a prediction means",
        "## The thesis's flaws",
    ],
}


def synthetic_sources() -> CardSources:
    data = load_synthetic(REPO / "data" / "synthetic")
    runs = load_runs("synthetic", REPO / "data" / "results")
    unavailable = unavailable_aliases("synthetic")
    return CardSources(
        "synthetic", runs, load_facts(), data.participants, data.catalogue, unavailable
    )


@pytest.fixture(scope="module")
def rendered() -> dict[str, str]:
    return render_cards(synthetic_sources())


def test_templates_hold_no_stray_numbers() -> None:
    for name in CARDS:
        assert stray_digits(template(name)) == [], name


def test_the_three_documents_have_their_sections(rendered: dict[str, str]) -> None:
    assert set(rendered) == set(CARDS)
    for name, headings in SECTIONS.items():
        assert rendered[name].startswith(SYNTHETIC_BANNER)
        for heading in headings:
            assert f"\n{heading}\n" in rendered[name], (name, heading)


def test_no_placeholder_is_left_and_nothing_leaks(rendered: dict[str, str]) -> None:
    for name, text in rendered.items():
        assert "{{" not in text and "}}" not in text, name
        assert not CODE_PATTERN.search(text) and not PID_PATTERN.search(text), name


def test_rendering_twice_gives_the_same_bytes(rendered: dict[str, str]) -> None:
    assert render_cards(synthetic_sources()) == rendered


def test_the_thesis_numbers_are_in_the_cards(rendered: dict[str, str]) -> None:
    assert "80.6%" in rendered["model-card.md"] and "79.0%" in rendered["model-card.md"]
    limitations = rendered["limitations-and-ethics.md"]
    assert "261[^" in limitations and "-1633.6[^" in limitations and "481.7[^" in limitations


def test_the_command_writes_the_files(tmp_path: Path) -> None:
    args = ["ml", "cards", "--source", "synthetic", "--out", str(tmp_path)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(CARDS)
    assert result.output.splitlines() == [f"wrote {name}" for name in CARDS]


def test_an_ambiguous_run_is_refused(tmp_path: Path) -> None:
    results = tmp_path / "results"
    for folder in (REPO / "data" / "results").iterdir():
        if folder.is_dir():
            shutil.copytree(folder, results / folder.name)
    replication = next(results.glob("2026-replication-synthetic-*"))
    shutil.copytree(replication, results / "2026-replication-synthetic-00000000")
    args = ["ml", "cards", "--source", "synthetic", "--out", str(tmp_path / "out")]
    result = CliRunner().invoke(app, [*args, "--results", str(results)])
    assert result.exit_code == 1
    assert "replication_2026: 2 results folders match" in result.output
    assert not (tmp_path / "out").exists()


def test_committed_synthetic_cards_are_current(rendered: dict[str, str]) -> None:
    """If this fails, run: uv run fbgc ml cards --source synthetic"""
    for name in CARDS:
        committed = REPO / "docs" / name
        assert committed.is_file(), f"docs/{name} is missing"
        text = committed.read_text(encoding="utf-8")
        if text.startswith(SYNTHETIC_BANNER):
            assert text == rendered[name], f"docs/{name} is stale"
        assert "pending 2b" not in text, f"docs/{name} still has a row waiting for 2b"
