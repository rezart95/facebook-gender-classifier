"""Coefficient keys resolved with one legacy lookup per request, and tied |g| in a stable order."""

from dataclasses import replace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fbgc_api.app import create_app
from fbgc_api.routes import run_tables, runs
from fbgc_api.settings import ApiSettings
from fbgc_api.snapshot.model import Snapshot
from fbgc_core.catalogue_model import Catalogue


def client_with(api_settings: ApiSettings, snapshot: Snapshot) -> TestClient:
    app = create_app(api_settings, routers=(runs.build, run_tables.build))
    app.state.snapshot = snapshot
    return TestClient(app)


def with_table(snapshot: Snapshot, run_id: str, name: str, table: pd.DataFrame) -> Snapshot:
    run = snapshot.runs[run_id]
    changed = replace(run, tables={**run.tables, name: table})
    return replace(snapshot, runs={**snapshot.runs, run_id: changed})


def test_the_legacy_map_is_built_once_per_request(
    api_settings: ApiSettings, snapshot: Snapshot, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = next(r for r, run in snapshot.runs.items() if "coefficients" in run.tables)
    legacy = [s for s in snapshot.data.catalogue.features if s.legacy_name][:4]
    table = snapshot.runs[run_id].tables["coefficients"].iloc[:1].copy()
    table = pd.concat([table.assign(feature_key=s.legacy_name) for s in legacy], ignore_index=True)
    calls: list[int] = []
    original = Catalogue.legacy_to_key
    monkeypatch.setattr(Catalogue, "legacy_to_key", lambda self: calls.append(1) or original(self))
    client = client_with(api_settings, with_table(snapshot, run_id, "coefficients", table))
    items = client.get(f"/v1/runs/{run_id}/coefficients").json()["items"]
    assert [item["catalogue_key"] for item in items] == [s.key for s in legacy]
    assert len(calls) == 1


def test_tied_abs_g_are_ordered_by_feature_key(
    api_settings: ApiSettings, snapshot: Snapshot
) -> None:
    run_id = next(r for r, run in snapshot.runs.items() if "group_tests" in run.tables)
    table = snapshot.runs[run_id].tables["group_tests"].sort_values("feature_key").head(4).copy()
    table["g"] = [0.5, -0.5, 0.5, 0.9]
    scrambled = table.iloc[[2, 1, 3, 0]]  # not in key order, three tied at |g| = 0.5
    client = client_with(api_settings, with_table(snapshot, run_id, "group_tests", scrambled))
    found = client.get(f"/v1/runs/{run_id}/group-tests", params={"sort": "abs_g"}).json()["items"]
    keys = list(table["feature_key"])
    assert [item["feature_key"] for item in found] == [keys[3], keys[0], keys[1], keys[2]]
