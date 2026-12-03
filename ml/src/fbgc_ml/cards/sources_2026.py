"""Where the 2026-model rows of the model card come from in 2b's results (the one mapping).

Templates name a card row (`{{m2026:cv_lightgbm_all:roc_auc}}`); this module maps the row to
2b's metric name in the run's summary rows (fold and repeat null). A run or metric that is not
there yet renders as "pending 2b", so the card can be rendered before 2b's runs exist.
"""

from __future__ import annotations

import re

PENDING_2B = "pending 2b"
MODELS = ("logit_enet", "lightgbm", "stepwise_aic")
FEATURE_SETS = ("all", "facebook", "survey")
NESTED_CV_ALIASES = frozenset(f"cv_{m}_{f}" for m in MODELS for f in FEATURE_SETS)
STABILITY_ALIASES = frozenset({"stability_2026", "stability_2019"})
ALIASES_2026 = NESTED_CV_ALIASES | STABILITY_ALIASES

NESTED_CV_ROWS = {
    "roc_auc": "roc_auc.mean",
    "roc_auc_lo": "roc_auc.p025",
    "roc_auc_hi": "roc_auc.p975",
    "pr_auc": "pr_auc.mean",
    "pr_auc_baseline": "baseline.pr_auc",
    "balanced_accuracy": "balanced_accuracy.mean",
    "brier_skill": "brier_skill.mean",
    "calibration_intercept": "calibration.intercept.mean",
    "calibration_slope": "calibration.slope.mean",
    "permutation_p": "permutation.roc_auc.p",
    "permutations": "permutation.count",
    "population": "population.n",
    "population_m": "population.n_m",
}
STABILITY_ROWS = {
    "resamples": "bootstrap.count",
    "model_size_median": "size.median",
    "reproduced": "reproduces_full_selection",
}


# Written by 2b only when it applies (see guards_2026): not part of the names the test requires.
STABILITY_OPTIONAL_ROWS = {"glm_errors": "glm_errors"}


def metric_name(alias: str, row: str) -> str:
    if alias not in ALIASES_2026:
        raise KeyError(f"{alias} is not a 2026-model alias")
    if alias not in STABILITY_ALIASES:
        return NESTED_CV_ROWS[row]
    return {**STABILITY_ROWS, **STABILITY_OPTIONAL_ROWS}[row]


# Spec 2c §7: no cross-tab cell below 5, so confusion cells computed from data count too
# (thesis constants are already public and stay exempt: they come from `thesis:`, not a run).
SIZE_METRIC = re.compile(
    r"(?:^|\.)(?:n|n_m|n_f|n_used|n_scored|n_m_scored|n_f_scored|train_rows|test_rows"
    r"|(?:tp|fp|tn|fn)_at_[0-9.]+)$"
)


# A group size that a card shows next to its total: the total minus the group is a group too.
COMPLEMENT_OF = {
    "test.n_m_scored": "test.n_scored",
    "test.n_f_scored": "test.n_scored",
    "population.n_m": "population.n",
    "population.n_f": "population.n",
}


def is_participant_count(metric: str) -> bool:
    """A run metric that counts participants (a group or sample size): never shown below 5."""
    return SIZE_METRIC.search(metric) is not None
