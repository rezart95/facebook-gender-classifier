"""Both worker pools start their children with `spawn`: fork from a threaded parent can deadlock
(Python 3.12 warns on Linux CI; this cannot be reproduced on Windows, which has no fork)."""

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import pytest

from fbgc_pipeline.extract import run as extract_run
from fbgc_pipeline.extract.options import FaithfulOptions
from fbgc_pipeline.locate.profile_finder import ProfileLocation
from fbgc_pipeline.validate import calibration_run
from fbgc_pipeline.window.observation import WindowPolicy

LOCATIONS = [ProfileLocation(1, "ALPHA", Path("a")), ProfileLocation(2, "BETA", Path("b"))]


class RecordingPool:
    """Stands in for ProcessPoolExecutor: runs the work in-process and keeps the keywords."""

    created: list[dict[str, Any]] = []

    def __init__(self, **keywords: Any) -> None:
        self.created.append(keywords)

    def __enter__(self) -> "RecordingPool":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def map(self, task: Callable[..., Any], items: Iterable[Any], chunksize: int = 1) -> list[Any]:
        return [task(item) for item in items]


@pytest.fixture
def pools(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    RecordingPool.created = []
    monkeypatch.setattr(extract_run, "ProcessPoolExecutor", RecordingPool)
    monkeypatch.setattr(calibration_run, "ProcessPoolExecutor", RecordingPool)
    return RecordingPool.created


def test_the_extraction_pool_uses_the_spawn_context(
    pools: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(extract_run, "extract_profile", lambda location, options: location)
    extract_run.extract_all(LOCATIONS, FaithfulOptions(WindowPolicy.ALL), workers=2)
    assert [p["mp_context"].get_start_method() for p in pools] == ["spawn"]


def test_the_calibration_pool_uses_the_spawn_context(
    pools: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(calibration_run, "list_profiles", lambda raw_dir: (LOCATIONS, []))
    monkeypatch.setattr(calibration_run, "profile_counts", lambda location, **kw: ("X", None))
    calibration_run.collect_word_counts(Path("raw"), {"ALPHA"}, [], WindowPolicy.ALL, workers=2)
    assert [p["mp_context"].get_start_method() for p in pools] == ["spawn"]
