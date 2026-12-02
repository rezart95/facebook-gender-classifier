"""The replication report's data counts, step() paths and diagnostic rows (fake 2019 bundle)."""

import pytest

from fbgc_ml.data.legacy_2019 import load_legacy_2019
from fbgc_ml.replication.report import render_report
from fbgc_ml.replication.runs import legacy_run
from fbgc_ml.rsample.sample import SampleKind


@pytest.fixture
def report(legacy_bundle) -> str:
    merged = load_legacy_2019(legacy_bundle.features, legacy_bundle.scales, legacy_bundle.info)
    return render_report(legacy_run(merged, SampleKind.REJECTION, "abc"), {}, {"rows": 324})


def test_the_data_section_counts_columns_and_candidates(report: str) -> None:
    data = report[report.index("## Data") : report.index("## Sampling kind")]
    assert "- candidates: 566 columns, 0 non-numeric, " in data
    assert " constant on training rows, " in data and " candidates" in data
