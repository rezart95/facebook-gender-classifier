"""The private runs of record pick the run the card means, even with leftover runs beside it.

A light or smoke run left in the private results root, a 2019 bootstrap on the default
rejection split, and a group-tests run nobody cites must not change which run a card shows,
and must not make the render fail; two runs of record that really tie still fail closed.
Every folder here is an invented toy record.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from fbgc_ml.cards.placeholders import CardError
from fbgc_ml.cards.runs import load_runs, run_selectors
from fbgc_ml.cards.sources_2026 import ALIASES_2026, FEATURE_SETS, MODELS
from fbgc_ml.modern.population import RULE
from fbgc_ml.modern.stability_run import population_2019
from fbgc_ml.rsample.sample import SampleKind

METRICS = pd.DataFrame({"metric": ["x"], "repeat": [None], "fold": [None], "value": [1.0]})


def folder(root: Path, name: str, record: dict) -> str:
    path = root / name
    path.mkdir(parents=True)
    run_id = f"toy-{name}"
    (path / "run.json").write_text(json.dumps({"run_id": run_id, **record}), encoding="utf-8")
    METRICS.astype({"repeat": "Int64", "fold": "Int64"}).to_parquet(path / "metrics.parquet")
    return run_id


def private_root(root: Path) -> dict[str, str]:
    """A full set of private runs of record plus leftovers; returns alias -> expected run id."""
    want = {}
    for era in ("2019", "2026"):
        base = {"era": era, "kind": "replication", "source": "private"}
        for kind in SampleKind:
            run_id = folder(root, f"rep{era}-{kind}", {**base, "params": {"sample_kind": kind}})
            if kind is SampleKind.ROUNDING:
                want[f"replication_{era}"] = run_id
    for model in MODELS:
        for features in FEATURE_SETS:
            for profile in ("full", "light", "smoke"):
                params = {"model": model, "feature_set": features, "profile": profile}
                record = {"era": "2026", "kind": "nested_cv", "source": "private"}
                name = f"cv-{model}-{features}-{profile}"
                run_id = folder(root, name, {**record, "params": params})
                if profile == "full":
                    want[f"cv_{model}_{features}"] = run_id
    stability = {"kind": "stability", "source": "private"}
    for profile in ("full", "light"):
        params = {"profile": profile, "population": RULE}
        run_id = folder(root, f"stab2026-{profile}", {**stability, "era": "2026", "params": params})
        if profile == "full":
            want["stability_2026"] = run_id
        for kind in SampleKind:
            params = {"profile": profile, "population": population_2019(kind)}
            run_id = folder(
                root, f"stab2019-{profile}-{kind}", {**stability, "era": "2019", "params": params}
            )
            if profile == "full" and kind is SampleKind.ROUNDING:
                want["stability_2019"] = run_id
    for copy in ("a", "b"):  # two group-tests runs: ambiguous, were the alias still loaded
        folder(root, f"groups-{copy}", {"era": "2026", "kind": "group_tests", "source": "private"})
    return want


def test_leftover_and_rejection_runs_do_not_change_the_runs_of_record(tmp_path: Path) -> None:
    want = private_root(tmp_path)
    runs = load_runs("private", tmp_path)
    assert set(runs) == set(want)
    assert {alias: run.record["run_id"] for alias, run in runs.items() if run} == want


def test_two_full_runs_of_one_model_still_fail_closed(tmp_path: Path) -> None:
    private_root(tmp_path)
    params = {"model": "lightgbm", "feature_set": "all", "profile": "full"}
    record = {"era": "2026", "kind": "nested_cv", "source": "private", "params": params}
    folder(tmp_path, "cv-lightgbm-all-full-again", record)
    with pytest.raises(CardError, match="cv_lightgbm_all: 2 results folders match"):
        load_runs("private", tmp_path)


def test_the_private_selectors_pin_profile_and_split() -> None:
    private = run_selectors("private")
    for alias in ALIASES_2026:
        assert private[alias]["params.profile"] == "full", alias
    rounding = population_2019(SampleKind.ROUNDING)
    assert private["stability_2019"]["params.population"] == rounding
    assert private["stability_2026"]["params.population"] == RULE
    for era in ("2019", "2026"):
        assert private[f"replication_{era}"]["params.sample_kind"] == "rounding"
    assert "group_tests_2026" not in private and "group_tests_2026" not in run_selectors(
        "synthetic"
    )
