"""The replication report: every thesis number next to the rerun, and the diagnosis of gaps.

Aggregates only (counts, AICs, estimates, test statistics, 2019 column names); never a code,
a P-ID or a row. Diagnosis order for a gap: sampling kind, row order, missing-value handling.
"""

from __future__ import annotations

from fbgc_ml.replication.report_items import item_rows, metrics_of
from fbgc_ml.replication.report_nine import NAME, nine_term_section
from fbgc_ml.replication.report_step import combined_fit_lines, near_tie_lines, script_path_lines
from fbgc_ml.replication.runs import ReplicationRun
from fbgc_ml.replication.thesis import (
    NULL_AIC,
    SCRIPT_START,
    SCRIPT_STEP_TERMS,
    THESIS_TERMS,
    training_males_from_null_aic,
)


def data_line(m: dict[str, float]) -> str:
    return (
        f"- candidates: {m['data.columns']:.0f} columns, {m['data.non_numeric']:.0f} non-numeric, "
        f"{m['data.constant_on_training_rows']:.0f} constant on training rows, "
        f"{m['data.candidates']:.0f} candidates"
    )


def kind_lines(checks: dict[str, dict[str, float]]) -> list[str]:
    """Per sampling kind: the training M count and the thesis model's confusion at 0.5."""
    expected = training_males_from_null_aic()
    lines = [
        f"The null AIC {NULL_AIC} implies {expected} M among the 254 training rows; the thesis "
        "model at 0.5 gave tn fp fn tp = 44 5 10 3."
    ]
    for kind, check in checks.items():
        lines.append(
            f"- {kind}: {check['train_m']:.0f} M in training; at 0.5 tn fp fn tp = "
            f"{check['tn']:.0f} {check['fp']:.0f} {check['fn']:.0f} {check['tp']:.0f}"
            + (
                f"; thesis terms missing: {check['thesis_terms_missing']:.0f}"
                if check["thesis_terms_missing"]
                else ""
            )
        )
    lines.append(
        "If no kind gives that training count, the rows are not in the 2019 order (or the "
        "labels differ), and every item that depends on the split differs with it."
    )
    return lines


def lost_term_lines(run: ReplicationRun) -> list[str]:
    """What a run could not use: thesis terms absent from the data, a skipped script path or
    nine-term model."""
    lines, lost, m = [], run.outcome.thesis_missing, metrics_of(run)
    if lost:
        lines.append(
            f"- thesis terms missing: {len(lost)} of {len(THESIS_TERMS)}: {', '.join(lost)}"
        )
    if m["model.script_path_available"] == 0.0:
        n = m["model.script_terms_missing"]
        lines.append(
            f"- script path skipped: {n:.0f} of {len(SCRIPT_START)} start terms unavailable"
        )
    if m.get("nine_term.available") == 0.0:
        n, of = m["nine_term.terms_missing"], len(SCRIPT_STEP_TERMS)
        lines.append(f"- {NAME} skipped: {n:.0f} of {of} terms unavailable")
    return lines


def missing_value_lines(run: ReplicationRun) -> list[str]:
    paths = run.outcome.paths
    return [
        f"- step() from null stopped with: {paths['step_null'].stopped}",
        *combined_fit_lines(paths),
        *script_path_lines(paths),
        f"- thesis model rows in use: {metrics_of(run)['model.n_used']:.0f} of 254",
        *lost_term_lines(run),
    ]


def faithful_lines(faithful: ReplicationRun) -> list[str]:
    f = metrics_of(faithful)
    return [
        "## 2026 faithful features, same people and split",
        "",
        f"- rows without a P-ID: {f['data.rows_without_pid']:.0f} "
        f"({f['faithful.duplicate_codes']:.0f} of them share a 2019 code)",
        f"- thesis model AIC {f['model.aic']:.4f} on {f['model.n_used']:.0f} rows",
        f"- test accuracy at 0.5: {f['test.accuracy_at_0.5']:.3f}; the CV-chosen threshold "
        f"{f['cv.threshold']:.2f} scores {f['cv.test_accuracy']:.3f}",
        *lost_term_lines(faithful),
        "",
    ]


def render_report(
    run: ReplicationRun,
    checks: dict[str, dict[str, float]],
    layout: dict[str, object],
    faithful: ReplicationRun | None = None,
) -> str:
    rows = item_rows(run)
    gaps = sum(line.endswith("| NO |") for line in rows)
    parts = [
        "# Replication of the 2019 model",
        "",
        f"Run `{run.results.run_id}`: {len(rows) - gaps} of {len(rows)} items reproduced.",
        "",
        "## Data",
        "",
        *(f"- {key}: {value}" for key, value in layout.items()),
        data_line(metrics_of(run)),
        "",
        "## Sampling kind and row order",
        "",
        *kind_lines(checks),
        "",
        "## Items",
        "",
        "| item | thesis | rerun | reproduced |",
        "|---|---|---|---|",
        *rows,
        "",
        "## Missing values",
        "",
        *missing_value_lines(run),
        "",
        "## Near ties",
        "",
        *near_tie_lines(run.outcome.paths),
        "",
        *nine_term_section(metrics_of(run)),
    ]
    if faithful is not None:
        parts += faithful_lines(faithful)
    return "\n".join(parts)
