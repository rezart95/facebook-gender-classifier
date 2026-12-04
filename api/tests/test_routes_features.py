"""Feature distributions per gender with shared edges, transforms, and the feature matrix."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fbgc_api.app import create_app
from fbgc_api.compute.distribution import distribution, summary
from fbgc_api.routes import features
from fbgc_api.settings import ApiSettings
from fbgc_api.snapshot.model import Snapshot

KEY = "msg_contacts_female_share"


@pytest.fixture(scope="module")
def client(api_settings: ApiSettings):
    with TestClient(create_app(api_settings, routers=(features.build,))) as started:
        yield started


def test_distribution_per_gender_on_shared_edges(client: TestClient) -> None:
    body = client.get(f"/v1/features/{KEY}/distribution", params={"bins": 10}).json()
    groups = body["groups"]
    assert set(groups) == {"all", "F", "M"}
    edges = groups["all"]["histogram"]["edges"]
    assert len(edges) == 11
    assert all(groups[g]["histogram"]["edges"] == edges for g in ("F", "M"))
    total = groups["all"]["summary"]
    assert total["n"] + total["n_missing"] == 367
    assert sum(groups["all"]["histogram"]["counts"]) == total["n"]
    assert groups["F"]["values"] is None
    assert body["group_test"]["run_id"].startswith("2026-group_tests-synthetic-")


def test_values_and_transforms(client: TestClient) -> None:
    raw = client.get(f"/v1/features/{KEY}/distribution", params={"include_values": True}).json()
    assert len(raw["groups"]["M"]["values"]) == raw["groups"]["M"]["summary"]["n"]
    logged = client.get(f"/v1/features/{KEY}/distribution", params={"transform": "log"}).json()
    assert logged["n_dropped"] >= 0 and logged["transform"] == "log"


def test_distribution_errors(client: TestClient) -> None:
    assert client.get("/v1/features/nope/distribution").status_code == 404
    assert client.get(f"/v1/features/{KEY}/distribution", params={"bins": 4}).status_code == 422


def test_matrix_columns_align_with_pids(client: TestClient) -> None:
    body = client.get("/v1/features/matrix", params={"keys": f"{KEY},msg_count"}).json()
    assert len(body["pids"]) == len(body["gender"]) == 367
    assert set(body["columns"]) == {KEY, "msg_count"}
    assert all(len(column) == 367 for column in body["columns"].values())


@pytest.mark.parametrize(
    ("keys", "code"),
    [
        (",".join(f"k{i}" for i in range(21)), "invalid_request"),
        ("msg_count,nope", "unknown_feature"),
    ],
)
def test_matrix_refusals(client: TestClient, keys: str, code: str) -> None:
    response = client.get("/v1/features/matrix", params={"keys": keys})
    assert response.status_code == 422 and response.json()["error"]["code"] == code
    assert client.get("/v1/features/matrix").status_code == 422


def test_summary_and_distribution_edge_cases() -> None:
    assert summary(np.array([]), 3)["mean"] is None
    assert summary(np.array([2.0]), 0)["sd"] is None
    values = pd.Series([np.nan, -1.0, 4.0], index=["S001", "S002", "S003"])
    gender = pd.Series(["F", "M", "F"], index=values.index)
    out = distribution(values, gender, "sqrt", 5, True)
    assert out["n_dropped"] == 1
    assert out["groups"]["F"]["values"] == [2.0]
    assert out["groups"]["F"]["summary"]["n_missing"] == 1


def test_matrix_values_equal_the_snapshot_and_a_missing_cell_is_null(
    client: TestClient, snapshot: Snapshot
) -> None:
    keys = ["msg_count", "msg_chars_mean", KEY]
    body = client.get("/v1/features/matrix", params={"keys": ",".join(keys)}).json()
    features = snapshot.data.features
    missing = features["msg_chars_mean"].isna()
    assert missing.sum() == 3
    for pid in (body["pids"][0], body["pids"][-1], *features.index[missing]):
        row = body["pids"].index(pid)
        for key in keys:
            expected = features.loc[pid, key]
            assert body["columns"][key][row] == (None if np.isnan(expected) else expected), (
                pid,
                key,
            )
    nulls = [i for i, value in enumerate(body["columns"]["msg_chars_mean"]) if value is None]
    assert [body["pids"][i] for i in nulls] == list(features.index[missing])
