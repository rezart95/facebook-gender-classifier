"""A synthetic render never overwrites a card that lacks the synthetic banner (the real cards)."""

from pathlib import Path

from typer.testing import CliRunner

from fbgc_ml.cards.build import CARDS
from fbgc_ml.cards.render import SYNTHETIC_BANNER
from fbgc_pipeline.cli import app

ARGS = ["ml", "cards", "--source", "synthetic", "--out"]


def test_a_card_without_the_banner_is_not_overwritten(tmp_path: Path) -> None:
    real = tmp_path / "model-card.md"
    real.write_text("# Model card\n\nRendered from the private results.\n", encoding="utf-8")
    result = CliRunner().invoke(app, [*ARGS, str(tmp_path)])
    assert result.exit_code == 1
    assert "model-card.md has no synthetic banner" in result.output
    assert real.read_text(encoding="utf-8").startswith("# Model card")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model-card.md"]  # nothing written


def test_synthetic_cards_and_missing_files_are_written(tmp_path: Path) -> None:
    (tmp_path / "data-card.md").write_text(SYNTHETIC_BANNER + "\n\nold\n", encoding="utf-8")
    result = CliRunner().invoke(app, [*ARGS, str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(CARDS)
    assert all(
        (tmp_path / name).read_text(encoding="utf-8").startswith(SYNTHETIC_BANNER) for name in CARDS
    )
