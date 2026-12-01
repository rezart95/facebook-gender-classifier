"""One replication-style run on a prepared table: selection, the thesis model, scoring, flaws.

- step() from the null model over every candidate column (the full trace is kept);
- step() from the five-term model stepwise.R built by hand (the script's own path);
- the thesis's eight-term model refitted directly, which drives the coefficient table, the
  thresholds and the test predictions (Fig. 3.1-3.3);
- flaw measurements on that model.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import pandas as pd

from fbgc_ml.glm.fit import GlmFit
from fbgc_ml.glm.frame import fit_terms
from fbgc_ml.glm.summary import coefficient_table
from fbgc_ml.replication import flaws
from fbgc_ml.replication.design import Split, candidate_columns
from fbgc_ml.replication.scoring import (
    accuracy,
    always_f_accuracy,
    best_thresholds,
    confusion,
    predict_probability,
    threshold_table,
)
from fbgc_ml.stepwise.step import StepResult, stepwise

RESPONSE = "y"


@dataclass
class Outcome:
    metrics: dict[str, float] = field(default_factory=dict)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    paths: dict[str, StepResult] = field(default_factory=dict)
    probability: pd.Series | None = None  # thesis model, test rows (NaN where unscored)
    thesis_missing: list[str] = field(default_factory=list)  # thesis terms not candidates


def trace_table(result: StepResult) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"step": r.step, "action": r.action, "feature_key": r.feature_key, "aic": r.aic}
            for r in result.trace
        ]
    )


def path_metrics(prefix: str, result: StepResult) -> dict[str, float]:
    return {
        f"{prefix}.start_aic": result.trace[0].aic,
        f"{prefix}.final_aic": result.model.fit.aic,
        f"{prefix}.terms": float(len(result.model.terms)),
        f"{prefix}.moves": float(sum(r.action in ("+", "-") for r in result.trace)),
        f"{prefix}.rows_changed_error": float(result.stopped == "rows_changed"),
        f"{prefix}.aic_not_improved": float(result.stopped == "aic_not_improved"),
    }


def score_metrics(fit: GlmFit, y_test: pd.Series, probability: pd.Series) -> dict[str, float]:
    out: dict[str, float] = {
        "model.aic": fit.aic,
        "model.deviance": fit.deviance,
        "model.n_used": float(fit.n),
        "test.always_f_accuracy": always_f_accuracy(y_test, probability),
    }
    for threshold in (0.5, 0.42):
        table = confusion(y_test, probability, threshold)
        out[f"test.accuracy_at_{threshold}"] = accuracy(table)
        out.update({f"test.{key}_at_{threshold}": float(v) for key, v in table.items()})
    low, high, best = best_thresholds(y_test, probability)
    out.update(
        {
            "test.tuned_threshold_low": low,
            "test.tuned_threshold_high": high,
            "test.tuned_accuracy": best,
        }
    )
    return out


def replicate(
    table: pd.DataFrame,
    label: pd.Series,
    split: Split,
    thesis_terms: Sequence[str],
    script_start: Sequence[str],
) -> Outcome:
    """`table` holds the explanatory columns; `label` is 1 for M, 0 for F, aligned with it."""
    candidates, counts = candidate_columns(table, split.train)
    data = table[candidates].assign(**{RESPONSE: label.to_numpy()})
    train, test = data[split.train], data[split.is_test]
    outcome = Outcome(metrics={f"data.{k}": float(v) for k, v in counts.items()})
    outcome.metrics.update(
        {"data.train_rows": float(len(train)), "data.test_rows": float(len(test))}
    )
    null_path = stepwise(train, RESPONSE, candidates)
    outcome.paths["step_null"] = null_path
    outcome.tables["stepwise"] = trace_table(null_path)
    outcome.metrics.update(path_metrics("step_null", null_path))
    unavailable = [term for term in script_start if term not in candidates]
    outcome.metrics["model.script_path_available"] = float(not unavailable)
    outcome.metrics["model.script_terms_missing"] = float(len(unavailable))
    if not unavailable:
        script = stepwise(train, RESPONSE, candidates, start=script_start)
        outcome.paths["step_script"] = script
        outcome.metrics.update(path_metrics("step_script", script))
    terms = [term for term in thesis_terms if term in candidates]
    outcome.thesis_missing = [term for term in thesis_terms if term not in candidates]
    outcome.metrics["model.thesis_terms_available"] = float(len(terms))
    outcome.metrics["model.thesis_terms_missing"] = float(len(outcome.thesis_missing))
    fit = fit_terms(train, RESPONSE, terms)
    probability = predict_probability(fit, test)
    outcome.probability = probability
    outcome.tables["coefficients"] = coefficient_table(fit)
    outcome.tables["thresholds"] = threshold_table(test[RESPONSE], probability)
    outcome.metrics.update(score_metrics(fit, test[RESPONSE], probability))
    outcome.metrics.update(flaws.separation_metrics(fit))
    outcome.metrics.update(flaws.odds_ratios(fit))
    outcome.metrics.update(flaws.balance_metrics(test[RESPONSE], probability))
    cv_cut, cv_accuracy, _ = flaws.cv_threshold(train, RESPONSE, terms)
    outcome.metrics.update(
        {
            "cv.threshold": cv_cut,
            "cv.oof_accuracy": cv_accuracy,
            "cv.test_accuracy": accuracy(confusion(test[RESPONSE], probability, cv_cut)),
        }
    )
    return outcome


def metric_frame(metrics: dict[str, float]) -> pd.DataFrame:
    rows = [
        {"metric": name, "fold": None, "value": float(value)} for name, value in metrics.items()
    ]
    return pd.DataFrame(rows, columns=["metric", "fold", "value"])
