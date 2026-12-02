"""Fill a card template: every placeholder becomes its value plus a footnote naming its source.

Footnotes are numbered by first appearance and shared by equal sources, so a render is a pure
function of the template and the resolver. A synthetic render starts with a banner; every
render ends with the sources and the runs used (run id, data fingerprint, commit).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from fbgc_ml.cards.placeholders import CardError, Placeholder, placeholders, stray_digits
from fbgc_ml.cards.safety import check_output

SYNTHETIC_BANNER = (
    "> **Synthetic placeholder.** The numbers below come from the synthetic dataset, the thesis "
    "and hand-entered facts, not from the participants' data. The repository owner renders this "
    "document again from the private results (`fbgc ml cards --source private`)."
)


@dataclass(frozen=True)
class Resolved:
    text: str
    note: str  # where the value comes from: run id and metric, or file and constant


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
    body = template
    for placeholder in placeholders(template):
        resolved = resolve(placeholder)
        number = notes.setdefault(resolved.note, len(notes) + 1)
        body = body.replace(placeholder.text, f"{resolved.text}[^{number}]", 1)
    parts = [banner, body.rstrip()] if banner else [body.rstrip()]
    parts.append(sources_section(notes, list(runs)))
    text = "\n\n".join(parts) + "\n"
    check_output(text)
    return text


def sources_section(notes: dict[str, int], runs: list[RunUsed]) -> str:
    lines = ["## Sources", ""]
    lines += [f"[^{number}]: {note}" for note, number in notes.items()]
    if runs:
        lines += ["", "Runs used:", "", "| Alias | Run | Data fingerprint | Commit |"]
        lines.append("|---|---|---|---|")
        lines += [
            f"| {r.alias} | `{r.run_id}` | `{r.fingerprint[:12]}` | `{r.commit[:7]}` |"
            for r in sorted(runs, key=lambda run: run.alias)
        ]
    return "\n".join(lines)
