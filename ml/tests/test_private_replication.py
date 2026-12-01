"""The thesis numbers that must reproduce on the real 2019 files (owner's machine only).

Marked private: deselected by default and never run in CI. The controller runs it in Task 21
with FBGC_2019_FEATURES, FBGC_2019_SCALES and FBGC_2019_INFO set to the three 2019 files.
Only aggregates appear in an assertion message: no assertion compares a frame, a Series or
their shapes (pytest would print the rows), and `legacy` itself is never an operand.
"""

import os
from pathlib import Path

import pytest

from fbgc_ml.data.legacy_2019 import Legacy2019, load_legacy_2019
from fbgc_ml.replication.runs import kind_check
from fbgc_ml.replication.thesis import HAND, matches, training_males_from_null_aic
from fbgc_ml.rsample.sample import SampleKind
from fbgc_ml.stats.hand_tests import HAND_VARIABLES, hand_metric_frame

pytestmark = pytest.mark.private
VARIABLES = ("FBGC_2019_FEATURES", "FBGC_2019_SCALES", "FBGC_2019_INFO")


@pytest.fixture(scope="module")
def legacy() -> Legacy2019:
    paths = [os.environ.get(name) for name in VARIABLES]
    if not all(paths):
        pytest.skip("set FBGC_2019_FEATURES, FBGC_2019_SCALES and FBGC_2019_INFO")
    return load_legacy_2019(*(Path(str(path)) for path in paths))


def test_the_merged_table_has_the_2019_layout(legacy: Legacy2019) -> None:
    assert legacy.report["rows"] == 324  # a count: a failure must not print the table
    assert legacy.report["labels"] == {"M": 63, "F": 261}


def test_chapter_one_reproduces_whatever_the_split(legacy: Legacy2019) -> None:
    columns = {section: legacy.table[column] for section, (column, _, _) in HAND_VARIABLES.items()}
    frame = hand_metric_frame(columns, legacy.label)
    metrics = dict(zip(frame["metric"], frame["value"], strict=True))
    gaps = {
        name: round(metrics[name], decimals + 2)
        for name, (printed, decimals) in HAND.items()
        if not matches(metrics[name], printed, decimals)
    }
    assert gaps == {}


def test_one_sampling_kind_gives_the_thesis_training_set(legacy: Legacy2019) -> None:
    counts = {str(kind): kind_check(legacy, kind)["train_m"] for kind in SampleKind}
    assert training_males_from_null_aic() in counts.values(), counts
