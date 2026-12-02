"""Numbers the cards derive from the thesis constants (`{{calc:<name>}}`), each with its recipe.

Only arithmetic on fbgc_ml.replication.thesis: the 2019 test table at 0.42 and at 0.5
(Fig. 3.2-3.3) and the chapter-1 group sizes (§1.1).
"""

from __future__ import annotations

from collections.abc import Callable

from fbgc_ml.replication.thesis import COEFFICIENTS, CONFUSION, HAND, THESIS_TERMS

AT_042, AT_05 = CONFUSION[0.42], CONFUSION[0.5]
N_M, N_F = int(HAND["s1_1.n_m"][0]), int(HAND["s1_1.n_f"][0])
TABLE = "thesis CONFUSION"


def scored(table: dict[str, int]) -> int:
    return sum(table.values())


CALCULATIONS: dict[str, tuple[Callable[[], float], str]] = {
    "scored_042": (lambda: scored(AT_042), f"derived: tn + fp + fn + tp at 0.42 ({TABLE})"),
    "correct_042": (lambda: AT_042["tn"] + AT_042["tp"], f"derived: tn + tp at 0.42 ({TABLE})"),
    "accuracy_042": (
        lambda: (AT_042["tn"] + AT_042["tp"]) / scored(AT_042),
        f"derived: (tn + tp) / scored at 0.42 ({TABLE})",
    ),
    "accuracy_05": (
        lambda: (AT_05["tn"] + AT_05["tp"]) / scored(AT_05),
        f"derived: (tn + tp) / scored at 0.5 ({TABLE})",
    ),
    "always_f_correct": (
        lambda: AT_042["tn"] + AT_042["fp"],
        f"derived: the F rows of the 2019 test table, tn + fp ({TABLE})",
    ),
    "always_f_accuracy": (
        lambda: (AT_042["tn"] + AT_042["fp"]) / scored(AT_042),
        f"derived: (tn + fp) / scored, calling everyone F ({TABLE})",
    ),
    "test_m": (lambda: AT_042["fn"] + AT_042["tp"], f"derived: fn + tp ({TABLE})"),
    "one_man_sensitivity": (
        lambda: 1 / (AT_042["fn"] + AT_042["tp"]),
        f"derived: 1 / (fn + tp), the sensitivity one man moves ({TABLE})",
    ),
    "sensitivity_042": (
        lambda: AT_042["tp"] / (AT_042["fn"] + AT_042["tp"]),
        f"derived: tp / (fn + tp) at 0.42 ({TABLE})",
    ),
    "correct_minus_always_f": (
        lambda: AT_042["tp"] - AT_042["fp"],
        f"derived: (tn + tp) - (tn + fp) at 0.42, the model's lead over always-F ({TABLE})",
    ),
    "thesis_max_abs_estimate": (
        lambda: max(abs(estimate) for estimate, *_ in COEFFICIENTS.values()),
        "derived: the largest |estimate| among the coefficients of thesis COEFFICIENTS (Fig. 3.1)",
    ),
    "thesis_max_std_error": (
        lambda: max(error for _, error, *_ in COEFFICIENTS.values()),
        "derived: the largest standard error among the coefficients of thesis COEFFICIENTS",
    ),
    "thesis_terms": (lambda: len(THESIS_TERMS), "derived: the terms of thesis THESIS_TERMS"),
    "default_threshold": (lambda: 0.5, "stepwise.R's first cut: M when P(M) is above 0.5"),
    "sample": (lambda: N_M + N_F, "derived: n_m + n_f of thesis HAND s1_1 (§1.1)"),
    "share_f": (lambda: N_F / (N_M + N_F), "derived: n_f / (n_m + n_f) of thesis HAND s1_1"),
}


def calculate(name: str) -> tuple[float, str]:
    if name not in CALCULATIONS:
        raise KeyError(name)
    function, note = CALCULATIONS[name]
    return float(function()), note
