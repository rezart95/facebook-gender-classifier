"""Fill a card template: every placeholder becomes its value plus a footnote naming its source.

Footnotes are numbered by first appearance and shared by equal sources, so a render is a pure
function of the template and the resolver. A synthetic render starts with a banner; every
render ends with the sources and the runs used (run id, data fingerprint, commit).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from fbgc_ml.cards.placeholders import (
    PLACEHOLDER,
    CardError,
    Placeholder,
    parse_placeholder,
    stray_digits,
)
from fbgc_ml.cards.safety import check_cell, check_output

SYNTHETIC_BANNER = (
    "> **Synthetic placeholder.** The numbers below come from the synthetic dataset, the thesis "
    "and hand-entered facts, not from the participants' data. The repository owner renders this "
    "document again from the private results (`fbgc ml cards --source private`)."
)


@dataclass(frozen=True)
class Resolved:
    text: str
    note: str  # where the value comes from: run id and metric, or file and constant
    count: int | None = None  # a people count: render refuses one below the smallest cell
    complement: int | None = None  # total minus count: refused too, or subtraction shows a group


@dataclass(frozen=True)
class RunUsed:
    alias: str
    run_id: str
    fingerprint: str
    commit: str


def render(
    template: str,
    resolve: Callable[[Placeholder], Resolved],
    runs: Iterable[RunUsed] = (),
    banner: str | None = None,
) -> str:
    stray = stray_digits(template)
    if stray:
        raise CardError("numbers outside placeholders: " + "; ".join(stray))
    notes: dict[str, int] = {}

    def fill(match: re.Match[str]) -> str:
        placeholder = parse_placeholder(match)
        resolved = _resolve(placeholder, resolve)
        number = notes.setdefault(resolved.note, len(notes) + 1)
        return f"{resolved.text}[^{number}]"

    body = PLACEHOLDER.sub(fill, template)
    if "{{" in body:
        raise CardError("a placeholder is left in the rendered card (a value holds one?)")
    parts = [banner, body.rstrip()] if banner else [body.rstrip()]
    parts.append(sources_section(notes, list(runs)))
    text = "\n\n".join(parts) + "\n"
    check_output(text)
    return text


def _resolve(placeholder: Placeholder, resolve: Callable[[Placeholder], Resolved]) -> Resolved:
    try:
        resolved = resolve(placeholder)
    except LookupError as error:
        raise CardError(f"no value for {placeholder.text}: {error}") from error
    if not resolved.text.strip():
        raise CardError(f"empty value for {placeholder.text}")
    if not resolved.note.strip():
        raise CardError(f"empty source note for {placeholder.text}")
    if resolved.count is not None:
        check_cell(resolved.count, placeholder.text)
    if resolved.complement is not None:
        check_cell(resolved.complement, f"{placeholder.text} (the total minus this count)")
    return resolved


def sources_section(notes: dict[str, int], runs: list[RunUsed]) -> str:
    lines = ["## Sources", ""]
    lines += [f"[^{number}]: {note}" for note, number in notes.items()]
    if runs:
        lines += ["", "Runs used:", "", "| Alias | Run | Data fingerprint | Commit |"]
        lines.append("|---|---|---|---|")
        lines += [
            f"| {r.alias} | `{r.run_id}` | `{r.fingerprint[:12]}` | `{r.commit[:7]}` |"
            for r in sorted(runs, key=lambda run: (run.alias, run.run_id))
        ]
    return "\n".join(lines)
