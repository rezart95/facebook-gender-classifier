"""The replication report's data counts, step() paths and diagnostic rows (fake 2019 bundle)."""

from dataclasses import replace

import pytest

from fbgc_ml.data.legacy_2019 import load_legacy_2019
from fbgc_ml.replication.report import render_report
from fbgc_ml.replication.report_items import item_rows
from fbgc_ml.replication.runs import legacy_run
from fbgc_ml.replication.thesis import SCRIPT_STEP_TERMS, THESIS_TERMS
from fbgc_ml.rsample.sample import SampleKind


@pytest.fixture
def merged(legacy_bundle):
    return load_legacy_2019(legacy_bundle.features, legacy_bundle.scales, legacy_bundle.info)


@pytest.fixture
def report(merged) -> str:
    return render_report(legacy_run(merged, SampleKind.REJECTION, "abc"), {}, {"rows": 324})


def section(text: str, heading: str) -> str:
    start = text.index(heading)
    end = text.find("\n## ", start + 1)
    return text[start : end if end > 0 else len(text)]


def test_the_data_section_counts_columns_and_candidates(report: str) -> None:
    data = section(report, "## Data")
    assert "- candidates: 566 columns, 0 non-numeric, " in data
    assert " constant on training rows, " in data and " candidates" in data


def test_a_complete_run_has_no_skip_line_and_every_new_section(report: str) -> None:
    assert "skipped" not in report
    assert "## Near ties" in report
    nine = section(report, "## Nine-term model (fit_step2)")
    for item in ("AIC", "confusion at 0.5", "confusion at 0.42", "tuned threshold (2019 grid)"):
        assert f"| nine-term model (fit_step2): {item} |" in nine
    assert "| [44, 5, 7, 6] |" in nine  # stepwise.R's only 0.42 table is on fit_step2


def test_the_items_add_the_script_path_the_always_f_row_and_the_2019_grid(report: str) -> None:
    items = section(report, "## Items")
    assert "| script path final terms | the nine of fit_step2 |" in items
    assert "| always-F baseline (scored test rows) | 49/62 = 79.0% | " in items
    assert "| test-tuned threshold (2019 grid 0.400-0.430) | 0.42 |" in items
    assert "- step() from the script's five-term model: stopped with " in report


def test_final_terms_are_compared_as_sets(merged) -> None:
    run = legacy_run(merged, SampleKind.REJECTION, "abc")
    for name, terms in (("step_null", THESIS_TERMS), ("step_script", SCRIPT_STEP_TERMS)):
        path = run.outcome.paths[name]
        path.model = replace(path.model, terms=list(reversed(terms)))
    rows = item_rows(run)
    assert next(r for r in rows if r.startswith("| step() from null: final terms")).endswith(
        "| yes |"
    )
    assert next(r for r in rows if r.startswith("| script path final terms")).endswith("| yes |")


def test_a_nine_term_model_without_its_terms_is_skipped_and_said(merged) -> None:
    without = replace(merged, table=merged.table.drop(columns=["user_personal.incubo"]).copy())
    run = legacy_run(without, SampleKind.REJECTION, "abc")
    text = render_report(run, {}, {})
    assert "- nine-term model (fit_step2) skipped: 1 of 9 terms unavailable" in text
    assert "| nine-term model (fit_step2): AIC |" not in text
