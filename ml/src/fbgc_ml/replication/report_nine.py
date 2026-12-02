"""The report's rows for the script's nine-term model (`fit_step2`), refitted directly.

stepwise.R scored `fit_step2` at 0.5, searched its threshold on seq(0.4, 0.43, by = 0.001) and
printed its only 0.42 table from it, so a gap in those items is read against these rows. They
are diagnostics: not counted among the reproduced items.
"""

from __future__ import annotations

from fbgc_ml.replication.report_items import row
from fbgc_ml.replication.thesis import CONFUSION, TUNED_THRESHOLD

NAME = "nine-term model (fit_step2)"


def nine_term_rows(m: dict[str, float]) -> list[str]:
    aic = f"{m['nine_term.aic']:.4f} ({m['nine_term.n_used']:.0f} rows)"
    rows = [f"| {NAME}: AIC | not printed | {aic} | - |"]
    for cut, cells in CONFUSION.items():
        ours = {key: int(m[f"nine_term.{key}_at_{cut}"]) for key in cells}
        thesis, rerun = list(cells.values()), list(ours.values())
        rows.append(row(f"{NAME}: confusion at {cut}", thesis, rerun, ours == cells))
    low, high = m["nine_term.tuned_2019_low"], m["nine_term.tuned_2019_high"]
    ok, tuned = m["nine_term.tuned_2019_has_042"] == 1.0, f"{low:.3f}-{high:.3f}"
    rows.append(row(f"{NAME}: tuned threshold (2019 grid)", TUNED_THRESHOLD, tuned, ok))
    return rows


def nine_term_section(m: dict[str, float]) -> list[str]:
    if m.get("nine_term.available") != 1.0:
        return []
    return [
        "## Nine-term model (fit_step2)",
        "",
        "Refitted directly on the training rows; diagnostics, not counted as items.",
        "",
        "| item | thesis | rerun | reproduced |",
        "|---|---|---|---|",
        *nine_term_rows(m),
        "",
    ]
