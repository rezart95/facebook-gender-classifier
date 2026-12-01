"""The rows of the replication report: each thesis number, the rerun's value, reproduced or not.

A value is reproduced when it rounds to what the thesis printed (thesis.matches).
"""

from __future__ import annotations

from fbgc_ml.replication.runs import ReplicationRun
from fbgc_ml.replication.thesis import (
    COEFFICIENTS,
    CONFUSION,
    FINAL_AIC,
    HAND,
    NULL_AIC,
    THESIS_TERMS,
    TUNED_THRESHOLD,
    matches,
)


def metrics_of(run: ReplicationRun) -> dict[str, float]:
    frame = run.results.tables["metrics"]
    return dict(zip(frame["metric"], frame["value"], strict=True))


def row(item: str, thesis: object, ours: object, ok: bool) -> str:
    return f"| {item} | {thesis} | {ours} | {'yes' if ok else 'NO'} |"


def model_rows(run: ReplicationRun, m: dict[str, float]) -> list[str]:
    path = run.outcome.paths["step_null"]
    start, aic = m["step_null.start_aic"], m["model.aic"]
    terms = ", ".join(path.model.terms) or "(none)"
    return [
        row("null AIC", NULL_AIC, f"{start:.4f}", matches(start, NULL_AIC, 4)),
        row("thesis model AIC", FINAL_AIC, f"{aic:.4f}", matches(aic, FINAL_AIC, 4)),
        row(
            "step() from null: final terms",
            "the eight of Fig. 3.1",
            terms,
            path.model.terms == list(THESIS_TERMS),
        ),
        row("step() from null: outcome", "a model", path.stopped, path.stopped == "best"),
    ]


def coefficient_rows(run: ReplicationRun) -> list[str]:
    frame = run.results.tables["coefficients"]
    table = dict(
        zip(
            frame["feature_key"],
            zip(frame["estimate"], frame["std_error"], strict=True),
            strict=True,
        )
    )
    rows = []
    for term, (estimate, error, _, _) in COEFFICIENTS.items():
        if term not in table:
            rows.append(row(f"estimate (SE) {term}", f"{estimate} ({error})", "missing", False))
            continue
        got, se = (float(value) for value in table[term])
        ok = matches(got, estimate, 4) and matches(se, error, 4)
        rows.append(
            row(f"estimate (SE) {term}", f"{estimate} ({error})", f"{got:.4f} ({se:.4f})", ok)
        )
    return rows


def scoring_rows(m: dict[str, float]) -> list[str]:
    rows = []
    for cut, cells in CONFUSION.items():
        ours = {key: int(m[f"test.{key}_at_{cut}"]) for key in cells}
        rows.append(
            row(
                f"confusion at {cut} (tn fp fn tp)",
                list(cells.values()),
                list(ours.values()),
                ours == cells,
            )
        )
    low, high = m["test.tuned_threshold_low"], m["test.tuned_threshold_high"]
    rows.append(
        row(
            "test-tuned threshold",
            TUNED_THRESHOLD,
            f"{low:.3f}-{high:.3f}",
            low <= TUNED_THRESHOLD <= high,
        )
    )
    scored = (m["test.n_scored"], m["test.n_m_scored"])
    rows.append(
        row(
            "scored test rows (M)",
            "62 (13)",
            f"{scored[0]:.0f} ({scored[1]:.0f})",
            scored == (62, 13),
        )
    )
    return rows


def hand_rows(m: dict[str, float]) -> list[str]:
    rows = []
    for name, (printed, decimals) in HAND.items():
        value = m.get(name)
        shown = "missing" if value is None else round(value, decimals + 2)
        rows.append(
            row(name, printed, shown, value is not None and matches(value, printed, decimals))
        )
    return rows


def item_rows(run: ReplicationRun) -> list[str]:
    m = metrics_of(run)
    return [*model_rows(run, m), *coefficient_rows(run), *scoring_rows(m), *hand_rows(m)]
