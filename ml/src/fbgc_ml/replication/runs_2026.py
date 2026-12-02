"""The replication runs on 2026 features: the faithful private run and the synthetic run.

- `faithful_run`: the 2026 faithful features of the same people and the same 2019 split,
  matched to P-IDs in memory (era 2026, private); it also writes the split per P-ID.
- `synthetic_run`: the synthetic deck with the same call on its own rows,
  `set.seed(50); sample(1:n, 70)` (era 2026, synthetic).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fbgc_ml.data.analysis import AnalysisData
from fbgc_ml.data.legacy_2019 import Legacy2019
from fbgc_ml.replication.design import SPLIT_SEED, SYNTHETIC_SPLIT_SEED, Split, r_split
from fbgc_ml.replication.model_run import Outcome, replicate
from fbgc_ml.replication.runs import ReplicationRun, assemble, run_record, to_2026
from fbgc_ml.replication.thesis import SCRIPT_START, SCRIPT_STEP_TERMS, THESIS_TERMS
from fbgc_ml.rsample.sample import SampleKind


def with_pids(outcome: Outcome, pids: pd.Series, split: Split) -> dict[str, pd.DataFrame]:
    """Test predictions per pid (scored rows only) and the split of every row."""
    assert outcome.probability is not None
    test_pids = pids[split.is_test].to_numpy()
    predictions = pd.DataFrame(
        {
            "pid": test_pids,
            "repeat": 0,
            "fold": None,
            "probability": outcome.probability.to_numpy(),
        }
    )
    split_table = pd.DataFrame(
        {"pid": pids.to_numpy(), "split": np.where(split.is_test, "test", "train")}
    )
    return {"predictions": predictions.dropna(subset=["probability"]), "split_2019": split_table}


def use_2019_names(outcome: Outcome, data: AnalysisData) -> None:
    """Name the missing thesis terms by their 2019 columns (the report may print those)."""
    back = dict(zip(to_2026(THESIS_TERMS, data), THESIS_TERMS, strict=True))
    outcome.thesis_missing = [back[term] for term in outcome.thesis_missing]


def run_2026(data: AnalysisData, table: pd.DataFrame, label: pd.Series, split: Split) -> Outcome:
    """`replicate` with every 2019 term list mapped to the 2026 keys, missing terms named back."""
    names = (THESIS_TERMS, SCRIPT_START, SCRIPT_STEP_TERMS)
    outcome = replicate(table, label, split, *(to_2026(terms, data) for terms in names))
    use_2019_names(outcome, data)
    return outcome


def faithful_run(
    data: AnalysisData, legacy: Legacy2019, pid_map: dict[str, str], kind: SampleKind, commit: str
) -> ReplicationRun:
    full = r_split(len(legacy.table), kind)
    pids = legacy.codes.map(pid_map)
    shared = legacy.codes.duplicated(keep=False)  # one P-ID could land in train and in test
    known = (pids.notna() & pids.isin(data.features.index) & ~shared).to_numpy()
    pids = pids[known].reset_index(drop=True)
    split = Split([], full.is_test[known])
    rows = pd.Index(pids.astype(str))
    table = data.features.loc[rows].reset_index(drop=True)
    label = data.label().loc[rows].reset_index(drop=True)
    outcome = run_2026(data, table, label, split)
    outcome.metrics["data.rows_without_pid"] = float((~known).sum())
    outcome.metrics["faithful.duplicate_codes"] = float(shared.sum())
    frame = table.assign(y=label, pid=pids)
    run = run_record("2026", "private", kind, SPLIT_SEED, frame, commit)
    return ReplicationRun(
        assemble(outcome, [], run, with_pids(outcome, pids, split)), outcome, split
    )


def synthetic_run(data: AnalysisData, commit: str) -> ReplicationRun:
    label = data.label()
    labelled = label.notna().to_numpy()
    pids = pd.Series(data.features.index[labelled], name="pid")
    table = data.features[labelled].reset_index(drop=True)
    y = label[labelled].reset_index(drop=True)
    kind = SampleKind.REJECTION
    split = r_split(len(table), kind, seed=SYNTHETIC_SPLIT_SEED)
    outcome = run_2026(data, table, y, split)
    frame = table.assign(y=y, pid=pids)
    run = run_record("2026", "synthetic", kind, SYNTHETIC_SPLIT_SEED, frame, commit)
    return ReplicationRun(
        assemble(outcome, [], run, with_pids(outcome, pids, split)), outcome, split
    )
