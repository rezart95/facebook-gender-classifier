"""The tidy R folder and the R runners: short files, one pinned image, no network."""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TIDY = REPO / "r-reference" / "tidy"
IMAGE = re.compile(r'R_IMAGE="(rocker/r-ver:[^"]+@sha256:[0-9a-f]{64})"')
STEPS = (
    "01_read",
    "02_chapter1",
    "03_split_columns",
    "04_stepwise",
    "05_thesis_model",
    "06_flaws",
    "json",
)


def test_every_tidy_file_is_there_and_short() -> None:
    assert sorted(p.stem for p in (TIDY / "R").glob("*.R")) == sorted(STEPS)
    for path in [TIDY / "run_all.R", TIDY / "README.md", *(TIDY / "R").glob("*.R")]:
        lines = path.read_text(encoding="utf-8").splitlines()
        assert len(lines) <= 150, path.name


def test_run_all_sources_every_step_in_order() -> None:
    text = (TIDY / "run_all.R").read_text(encoding="utf-8")
    positions = [text.index(f'"{step}.R"') for step in ("json", *STEPS[:-1])]
    assert positions == sorted(positions)


def test_both_runners_pin_the_same_image_and_cut_the_network() -> None:
    images = set()
    for name in ("r_fixtures.sh", "r_tidy.sh"):
        text = (REPO / "tools" / name).read_text(encoding="utf-8")
        images.update(IMAGE.findall(text))
        assert "docker run --rm --network none" in text
    assert len(images) == 1


def test_the_tidy_r_reads_no_private_data() -> None:
    for path in (TIDY / "R").glob("*.R"):
        text = path.read_text(encoding="utf-8")
        assert ".RData" not in text and "load(" not in text, path.name


def test_the_workflow_runs_both_checks_with_read_only_rights() -> None:
    text = (REPO / ".github" / "workflows" / "r-reference.yml").read_text(encoding="utf-8")
    assert "permissions:\n  contents: read\n" in text
    assert 'bash tools/r_fixtures.sh --out "$RUNNER_TEMP/fixtures"' in text
    assert 'uv run python tools/r_fixture_drift.py "$RUNNER_TEMP/fixtures"' in text
    assert "run: bash tools/r_tidy.sh" in text
    assert text.count('- "r-reference/**"') == 2  # push and pull_request paths


def test_the_workflow_has_a_timeout_and_watches_the_locked_environment() -> None:
    text = (REPO / ".github" / "workflows" / "r-reference.yml").read_text(encoding="utf-8")
    assert "    timeout-minutes: " in text
    for path in ("uv.lock", "pyproject.toml", "core/**"):
        assert text.count(f'- "{path}"') == 2, path  # push and pull_request paths
