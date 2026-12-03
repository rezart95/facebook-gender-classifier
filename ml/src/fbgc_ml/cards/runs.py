"""The runs of record (runs.yaml): one results folder per alias, chosen by run.json fields.

A selector such as `{kind: nested_cv, params.model: lightgbm}` must match exactly one folder
under the results root; two matches are an error, never a guess.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from fbgc_ml.cards.placeholders import CardError
from fbgc_ml.cards.render import RunUsed
from fbgc_ml.cards.sources_2026 import ALIASES_2026
from fbgc_ml.results.summary import run_records, summary_metrics

Selector = dict[str, str] | None


@dataclass(frozen=True)
class Run:
    alias: str
    record: dict
    metrics: dict[str, float]

    def used(self) -> RunUsed:
        record = self.record
        return RunUsed(self.alias, record["run_id"], record["fingerprint"], record["git_commit"])


def run_selectors(source: str) -> dict[str, Selector]:
    text = Path(__file__).with_name("runs.yaml").read_text(encoding="utf-8")
    selectors = yaml.safe_load(text)
    if source not in selectors:
        raise CardError(f"runs.yaml has no runs of record for source {source!r}")
    return selectors[source]


def field(record: dict, dotted: str) -> object:
    value: object = record
    for part in dotted.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    return value


def matches(record: dict, selector: dict[str, str]) -> bool:
    return all(str(field(record, key)) == str(want) for key, want in selector.items())


def select(
    records: list[tuple[Path, dict]], alias: str, selector: dict[str, str], source: str
) -> tuple[Path, dict] | None:
    found = [(folder, record) for folder, record in records if matches(record, selector)]
    if len(found) > 1:
        raise CardError(f"{alias}: {len(found)} results folders match its selector")
    if not found:
        if source == "synthetic" and alias in ALIASES_2026:
            return None  # rendered as "pending 2b" (a private render never guesses)
        raise CardError(f"{alias}: no results folder matches its selector")
    return found[0]


def unavailable_aliases(source: str) -> frozenset[str]:
    """The aliases runs.yaml sets to null for `source` (the run does not exist there)."""
    return frozenset(alias for alias, selector in run_selectors(source).items() if not selector)


def load_runs(source: str, root: Path) -> dict[str, Run | None]:
    """Every alias of `source`; None where there is no run or a synthetic 2b run is not there."""
    records = run_records(root) if root.is_dir() else []
    out: dict[str, Run | None] = {}
    for alias, selector in run_selectors(source).items():
        chosen = None if selector is None else select(records, alias, selector, source)
        out[alias] = None if chosen is None else Run(alias, chosen[1], summary_metrics(chosen[0]))
    return out
