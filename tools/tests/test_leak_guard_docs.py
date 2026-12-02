"""Leak guard: documents (docs/) and the R reference (r-reference/) never name a P-ID."""

import importlib.util
from pathlib import Path

import pytest

GUARD_PATH = Path(__file__).resolve().parents[1] / "leak_guard.py"
_spec = importlib.util.spec_from_file_location("leak_guard_docs_under_test", GUARD_PATH)
assert _spec is not None and _spec.loader is not None
leak_guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(leak_guard)

PID = "P" + "042"
FINDING = "contains a participant id (P-ID)"


def check(rel: str, text: str) -> list[str]:
    return leak_guard.check_file(rel, text.encode("utf-8"), set(), set(), True)


@pytest.mark.parametrize(
    "rel", ["docs/model-card.md", "docs/thesis/README.md", "r-reference/tidy/R/01_read.R"]
)
def test_a_pid_in_docs_or_the_r_reference_is_refused(rel: str) -> None:
    assert check(rel, f"the person {PID} was scored") == [f"{rel}: {FINDING}"]


@pytest.mark.parametrize("rel", ["docs/data-card.md", "r-reference/tidy/README.md"])
def test_aggregates_pass(rel: str) -> None:
    assert check(rel, "261 F and 63 M; S-IDs such as S001 are synthetic") == []


@pytest.mark.parametrize("rel", ["docsets/notes.md", "r-reference-old/x.R", "web/docs/a.md"])
def test_the_prefix_must_match_a_whole_folder(rel: str) -> None:
    assert FINDING not in " ".join(check(rel, f"id {PID}"))


def test_the_new_prefixes_are_listed() -> None:
    assert {"docs/", "r-reference/"} <= set(leak_guard.PID_FREE_PREFIXES)
