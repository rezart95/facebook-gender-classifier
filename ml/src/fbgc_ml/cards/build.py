"""Render the three documents from their templates (`fbgc ml cards`).

Each card lists only the runs its own placeholders cite. Rendering is deterministic: the same
results, facts and templates give the same bytes.
"""

from __future__ import annotations

from pathlib import Path

from fbgc_ml.cards.guards_2026 import for_source
from fbgc_ml.cards.placeholders import placeholders
from fbgc_ml.cards.render import SYNTHETIC_BANNER, RunUsed, render
from fbgc_ml.cards.resolver import CardSources

CARDS = ("model-card.md", "data-card.md", "limitations-and-ethics.md")
TEMPLATES = Path(__file__).with_name("templates")
RUN_SOURCES = ("metric", "m2026", "agree", "param")  # placeholder sources that read a run


def template(name: str) -> str:
    return (TEMPLATES / name).read_text(encoding="utf-8")


def runs_cited(text: str, sources: CardSources) -> list[RunUsed]:
    aliases = {p.argument.partition(":")[0] for p in placeholders(text) if p.source in RUN_SOURCES}
    return [run.used() for alias, run in sources.runs.items() if alias in aliases and run]


def render_cards(sources: CardSources) -> dict[str, str]:
    banner = SYNTHETIC_BANNER if sources.source == "synthetic" else None
    out = {}
    for name in CARDS:
        text = for_source(template(name), sources.source)
        out[name] = render(text, sources.resolve, runs_cited(text, sources), banner)
    return out
