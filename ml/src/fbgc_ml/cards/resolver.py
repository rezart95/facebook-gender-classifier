"""Resolve one placeholder to its text and source note, from every source the cards cite.

thesis / code (constants), fact (facts.yaml), metric (a run of record), m2026 (a 2b row via
sources_2026), agree (yes or no: a run value reproduces a thesis one), catalogue (feature counts),
people (participant counts, never below 5), calc (arithmetic on the thesis constants). Every
value that counts participants is returned with `count=`, and with `complement=` (the total minus
the count) where a total is shown, so the renderer refuses either below the smallest cell.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from fbgc_core.catalogue_model import Catalogue
from fbgc_ml.cards.agree import parse, reproduced
from fbgc_ml.cards.constants import code_value, thesis_value
from fbgc_ml.cards.derived import calculate
from fbgc_ml.cards.features import feature_count
from fbgc_ml.cards.placeholders import CardError, Placeholder, format_value
from fbgc_ml.cards.render import Resolved
from fbgc_ml.cards.runs import Run
from fbgc_ml.cards.safety import check_cell
from fbgc_ml.cards.sources_2026 import (
    ALIASES_2026,
    COMPLEMENT_OF,
    PENDING_2B,
    is_participant_count,
    metric_name,
)

NOT_SUPPLIED = "to be supplied by the owner"
SYNTHETIC_NA = "n/a in the synthetic render"


def load_facts() -> dict[str, dict]:
    text = Path(__file__).with_name("facts.yaml").read_text(encoding="utf-8")
    return yaml.safe_load(text)


@dataclass(frozen=True)
class CardSources:
    source: str  # "synthetic" or "private"
    runs: dict[str, Run | None]
    facts: dict[str, dict]
    people: pd.DataFrame  # pid, wave, gender, has_messages, has_survey
    catalogue: Catalogue
    unavailable: frozenset[str] = frozenset()  # aliases runs.yaml sets to null for this source

    def resolve(self, placeholder: Placeholder) -> Resolved:
        try:
            return self._resolve(placeholder)
        except KeyError as error:
            raise CardError(f"unknown name {error} in {placeholder.text}") from error

    def _resolve(self, placeholder: Placeholder) -> Resolved:
        kind, argument, fmt = placeholder.source, placeholder.argument, placeholder.fmt
        if kind == "thesis":
            return self.number(*thesis_value(argument), fmt)
        if kind == "code":
            return self.number(*code_value(argument), fmt)
        if kind == "calc":
            return self.number(*calculate(argument), fmt)
        if kind == "fact":
            return self.fact(argument, fmt)
        if kind in ("metric", "m2026"):
            alias, _, name = argument.partition(":")
            return self.metric(alias, metric_name(alias, name) if kind == "m2026" else name, fmt)
        if kind == "agree":
            return self.agree(argument, fmt)
        if kind == "catalogue":
            return self.number(*feature_count(self.catalogue, argument), fmt)
        if kind == "people":
            return self.people_count(argument, fmt)
        raise CardError(f"unknown placeholder source {kind!r} in {placeholder.text}")

    @staticmethod
    def number(value: float | str, note: str, fmt: str | None) -> Resolved:
        return Resolved(format_value(value, fmt), note)

    def fact(self, key: str, fmt: str | None) -> Resolved:
        if key not in self.facts:
            raise CardError(f"facts.yaml has no entry {key!r}")
        entry = self.facts[key]
        if entry.get("value") is None:
            return Resolved(
                NOT_SUPPLIED, f"facts.yaml `{key}`: not supplied yet ({entry['source']})"
            )
        return self.number(entry["value"], f"facts.yaml `{key}`: {entry['source']}", fmt)

    def metric(self, alias: str, name: str, fmt: str | None) -> Resolved:
        if alias not in self.runs:
            raise CardError(f"runs.yaml has no alias {alias!r} for {self.source}")
        if alias in self.unavailable:
            if self.source != "synthetic":
                raise CardError(f"runs.yaml names no {alias} run for the private render")
            return Resolved(SYNTHETIC_NA, f"runs.yaml: no {alias} run among the synthetic results")
        run = self.runs[alias]
        pending = self.source == "synthetic" and alias in ALIASES_2026
        if (run is None or name not in run.metrics) and pending:
            return Resolved(PENDING_2B, f"no `{name}` in a {alias} run yet (2b)")
        if run is None:
            raise CardError(f"no results folder for {alias}")
        if name not in run.metrics:
            raise CardError(f"run {run.record['run_id']} has no metric {name!r}")
        value = run.metrics[name]
        count = complement = None
        if is_participant_count(name) and float(value).is_integer():
            count = check_cell(int(value), f"metric {name!r} of {alias}")
            total = run.metrics.get(COMPLEMENT_OF.get(name, ""))
            if total is not None:
                complement = int(total) - count
        note = f"run `{run.record['run_id']}`, metric `{name}`"
        return Resolved(format_value(value, fmt), note, count, complement)

    def agree(self, argument: str, fmt: str | None) -> Resolved:
        alias, name, kind, reference, decimals = parse(argument)
        found = self.metric(alias, name, "f6")
        if found.text in (SYNTHETIC_NA, PENDING_2B):
            return Resolved(format_value(found.text, fmt), found.note)
        verdict, note = reproduced(float(found.text), kind, reference, decimals)
        return Resolved(format_value(verdict, fmt), f"{found.note}; {note}")

    def people_count(self, argument: str, fmt: str | None) -> Resolved:
        people = self.people
        what, _, value = argument.partition(".")
        complement = None
        if what == "total":
            count = len(people)
        elif what in ("gender", "wave"):
            count = int((people[what].astype(str) == value).sum())
        elif what in ("has_messages", "has_survey"):
            count = int(people[what].astype(bool).sum())
        else:
            raise CardError(f"unknown people count {argument!r}")
        if what != "total":
            complement = len(people) - count
        table = (
            "data/synthetic/participants.csv"
            if self.source == "synthetic"
            else ("the anonymized participants table (private zone)")
        )
        note = f"{table}: {argument.replace('.', ' = ')}"
        text = format_value(check_cell(count, argument), fmt)
        return Resolved(text, note, count, complement)
