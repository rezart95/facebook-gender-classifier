"""The 2019 replication run on the 2019 feature table, and what every run record shares.

- `legacy_run`: the 2019 feature table with its 2019 column names (era 2019, private).
- `kind_check`: the thesis model under one sampling kind, for the report's diagnosis.
The 2026 runs (faithful and synthetic) are in `runs_2026`.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from fbgc_ml.data.analysis import AnalysisData
from fbgc_ml.data.legacy_2019 import Legacy2019
from fbgc_ml.glm.frame import fit_terms
from fbgc_ml.replication.design import SPLIT_SEED, TEST_SIZE, Split, r_split
from fbgc_ml.replication.model_run import RESPONSE, Outcome, metric_frame, replicate
from fbgc_ml.replication.scoring import confusion, predict_probability
from fbgc_ml.replication.thesis import SCRIPT_START, THESIS_TERMS
from fbgc_ml.results.folder import RunResults, new_run
from fbgc_ml.results.identity import fingerprint
from fbgc_ml.rsample.sample import SampleKind
from fbgc_ml.stats.hand_tests import HAND_VARIABLES, hand_metric_frame

UNMAPPED = "no 2026 key: "  # stands in for a 2019 term the catalogue does not know
MODEL_TYPE = "stepwise_logit"
CV_SCHEME = "holdout of 70 (R sample); threshold by 10-fold CV on training rows, seed 2026"


@dataclass
class ReplicationRun:
    results: RunResults
    outcome: Outcome
    split: Split


def params(kind: SampleKind, seed: int) -> dict[str, object]:
    return {
        "sample_kind": str(kind),
        "split_seed": seed,
        "test_size": TEST_SIZE,
        "direction": "both",
        "start": "null",
        "k": 2,
        "thesis_terms": list(THESIS_TERMS),
    }


def to_2026(names: tuple[str, ...], data: AnalysisData) -> list[str]:
    """The 2026 key of each 2019 name; a name without one becomes a column that does not exist,
    so the run counts it as missing instead of silently shortening the model."""
    mapping = data.catalogue.legacy_to_key()
    return [mapping.get(name, UNMAPPED + name) for name in names]


def assemble(
    outcome: Outcome,
    extra: list[pd.DataFrame],
    run: dict[str, object],
    more: dict[str, pd.DataFrame],
) -> RunResults:
    metrics = pd.concat([metric_frame(outcome.metrics), *extra], ignore_index=True)
    return RunResults(run, {"metrics": metrics, **outcome.tables, **more})


def run_record(
    era: str, source: str, kind: SampleKind, seed: int, frame: pd.DataFrame, commit: str
) -> dict[str, object]:
    return new_run(
        era=era,
        kind="replication",
        model_type=MODEL_TYPE,
        source=source,
        params=params(kind, seed),
        data_hash=fingerprint(frame),
        seed=seed,
        commit=commit,
        cv_scheme=CV_SCHEME,
    )


def legacy_run(legacy: Legacy2019, kind: SampleKind, commit: str) -> ReplicationRun:
    split = r_split(len(legacy.table), kind)
    outcome = replicate(legacy.table, legacy.label, split, THESIS_TERMS, SCRIPT_START)
    hand = {s: legacy.table[c] for s, (c, _, _) in HAND_VARIABLES.items() if c in legacy.table}
    frame = legacy.table.assign(y=legacy.label)
    run = run_record("2019", "private", kind, SPLIT_SEED, frame, commit)
    results = assemble(outcome, [hand_metric_frame(hand, legacy.label)], run, {})
    return ReplicationRun(results, outcome, split)


def kind_check(legacy: Legacy2019, kind: SampleKind) -> dict[str, float]:
    """Training M count and the thesis model's confusion at 0.5 under one sampling kind."""
    split = r_split(len(legacy.table), kind)
    data = legacy.table.assign(**{RESPONSE: legacy.label.to_numpy()})
    terms = [t for t in THESIS_TERMS if t in data]
    fit = fit_terms(data[split.train], RESPONSE, terms)
    test = data[split.is_test]
    table = confusion(test[RESPONSE], predict_probability(fit, test), 0.5)
    return {
        "train_m": float(legacy.label[split.train].sum()),
        "thesis_terms_missing": float(len(THESIS_TERMS) - len(terms)),
        **table,
    }
