"""Command `fbgc ml cards`: render the model card, the data card and the limitations chapter.

Synthetic: results data/results, people data/synthetic (the committed cards carry a banner).
Private: results and the anonymized participants under FBGC_PRIVATE_DIR (controller only);
the cards hold aggregates only, and only the file names written are printed.
A card rule broken by a template, a source or a missing run prints one line and exits 1,
with nothing written. A synthetic render also refuses, writing nothing, when the output folder
holds a card without the synthetic banner: that is a real card, never overwritten by placeholders.
"""

from __future__ import annotations

from pathlib import Path

import typer

from fbgc_ml.cards.build import render_cards
from fbgc_ml.cards.placeholders import CardError
from fbgc_ml.cards.render import SYNTHETIC_BANNER
from fbgc_ml.cards.resolver import CardSources, load_facts
from fbgc_ml.cards.runs import load_runs, unavailable_aliases
from fbgc_ml.cli.common import Source, results_root, synthetic_dir
from fbgc_ml.data.analysis import AnalysisData, load_private, load_synthetic
from fbgc_pipeline.anonymize.run import ANONYMIZED_DIR
from fbgc_pipeline.cli.common import private_zone, repo_root


def card_sources(source: Source, results: Path | None) -> CardSources:
    data: AnalysisData
    if source is Source.SYNTHETIC:
        data = load_synthetic(synthetic_dir())
    else:
        data = load_private(private_zone().private_dir / ANONYMIZED_DIR)
    runs = load_runs(str(source), results_root(source, results))
    return CardSources(
        str(source),
        runs,
        load_facts(),
        data.participants,
        data.catalogue,
        unavailable_aliases(str(source)),
    )


def real_cards_in(folder: Path, names: list[str]) -> list[str]:
    """The cards in `folder` that a synthetic render would overwrite but carry no banner."""
    return [
        name
        for name in names
        if (folder / name).is_file()
        and not (folder / name).read_text(encoding="utf-8").startswith(SYNTHETIC_BANNER)
    ]


def cards(
    source: Source = typer.Option(..., help="synthetic (data/results) or private."),
    out: Path | None = typer.Option(None, help="Output folder (default docs/)."),
    results: Path | None = typer.Option(None, help="Results root (default by source)."),
) -> None:
    """Render docs/model-card.md, docs/data-card.md and docs/limitations-and-ethics.md."""
    try:
        rendered = render_cards(card_sources(source, results))
    except CardError as error:
        typer.echo(f"refusing to render the cards: {error}")
        raise typer.Exit(1) from error
    folder = out if out is not None else repo_root() / "docs"
    real = real_cards_in(folder, list(rendered)) if source is Source.SYNTHETIC else []
    if real:
        typer.echo(f"refusing to overwrite: {', '.join(real)} has no synthetic banner")
        raise typer.Exit(1)
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in rendered.items():
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
        typer.echo(f"wrote {name}")
