"""`/v1/runs` and every stored table: filters, repeats, catalogue keys, sorting, 404 codes."""

import math

import pytest
from fastapi.testclient import TestClient

from fbgc_api.app import create_app
from fbgc_api.routes import run_tables, runs
from fbgc_api.settings import ApiSettings


@pytest.fixture(scope="module")
def client(api_settings: ApiSettings):
    app = create_app(api_settings, routers=(runs.build, run_tables.build))
    with TestClient(app) as started:
        yield started


def run_of(client: TestClient, kind: str) -> dict:
    found = client.get("/v1/runs", params={"kind": kind}).json()["items"]
    assert found, kind
    return found[0]


def test_runs_list_their_tables(client: TestClient, nested_run_id: str) -> None:
    items = client.get("/v1/runs").json()["items"]
    assert {item["kind"] for item in items} >= {"replication", "group_tests", "nested_cv"}
    nested = client.get(f"/v1/runs/{nested_run_id}").json()
    assert {"calibration", "importance", "permutation", "predictions"} <= set(nested["has"])
    assert client.get("/v1/runs", params={"era": "2019"}).json()["items"] == []
    assert client.get("/v1/runs", params={"colour": "x"}).status_code == 422
    assert client.get("/v1/runs/nope").json()["error"]["code"] == "not_found"


def test_metrics_carry_repeat_and_filter(client: TestClient, nested_run_id: str) -> None:
    path = f"/v1/runs/{nested_run_id}/metrics"
    every = client.get(path).json()["items"]
    assert {(m["metric"], m["repeat"], m["fold"]) for m in every} >= {("test.roc_auc", None, None)}
    repeat_one = client.get(path, params={"repeat": 1}).json()["items"]
    assert [m["value"] for m in repeat_one] == [0.62]
    assert len(client.get(path, params={"prefix": "param."}).json()["items"]) == 1
    assert len(client.get(path, params={"fold": 2}).json()["items"]) == 1


def test_coefficients_have_odds_ratios_and_catalogue_keys(client: TestClient) -> None:
    replication = run_of(client, "replication")
    items = client.get(f"/v1/runs/{replication['run_id']}/coefficients").json()["items"]
    assert items[0]["feature_key"] == "(Intercept)" and items[0]["catalogue_key"] is None
    term = next(item for item in items[1:] if item["estimate"] is not None)
    assert term["catalogue_key"] == term["feature_key"]
    assert math.isclose(term["odds_ratio"], math.exp(term["estimate"]))


def test_the_simple_tables(client: TestClient, nested_run_id: str) -> None:
    replication = run_of(client, "replication")["run_id"]
    steps = client.get(f"/v1/runs/{replication}/stepwise").json()["items"]
    assert steps[0]["step"] == 0
    thresholds = client.get(f"/v1/runs/{replication}/thresholds").json()["items"]
    assert len(thresholds) == 99
    calibration = client.get(f"/v1/runs/{nested_run_id}/calibration").json()["items"]
    assert calibration[1]["observed"] == 0.28  # calibration_bins.observed is NOT NULL (T12 fixture)
    importance = client.get(f"/v1/runs/{nested_run_id}/importance").json()["items"]
    assert len(importance) == 2 and None in (
        importance[1]["lo"],
        importance[0]["lo"],
    )  # NaN -> null
    assert len(client.get(f"/v1/runs/{nested_run_id}/permutation").json()["items"]) == 2
    absent = client.get(f"/v1/runs/{replication}/calibration")
    assert absent.status_code == 404 and absent.json()["error"]["code"] == "table_absent"


def test_group_tests_by_family_and_sort(client: TestClient) -> None:
    run_id = run_of(client, "group_tests")["run_id"]
    path = f"/v1/runs/{run_id}/group-tests"
    by_key = client.get(path).json()["items"]
    keys = [item["feature_key"] for item in by_key]
    assert keys == sorted(keys) and all(item["family"] for item in by_key)
    survey = client.get(path, params={"family": "survey_big_five"}).json()["items"]
    assert len(survey) == 5
    by_p = [i["p_bh"] for i in client.get(path, params={"sort": "p_bh"}).json()["items"]]
    tested = [p for p in by_p if p is not None]
    assert tested == sorted(tested) and by_p[: len(tested)] == tested
    by_g = client.get(path, params={"sort": "abs_g"}).json()["items"]
    sizes = [abs(item["g"]) for item in by_g if item["g"] is not None]
    assert sizes == sorted(sizes, reverse=True)
    correlations = client.get(f"/v1/runs/{run_id}/correlations").json()["items"]
    assert correlations and {"a", "b", "rho", "n"} == set(correlations[0])


def test_catalogue_key_maps_legacy_names_and_refuses_unknown(snapshot) -> None:
    columns = set(snapshot.data.features.columns)
    legacy = next(
        s
        for s in snapshot.data.catalogue.features
        if s.legacy_name and s.legacy_name not in columns
    )
    catalogue_key = runs.catalogue_keys(snapshot)
    assert catalogue_key(str(legacy.legacy_name)) == legacy.key != legacy.legacy_name
    assert catalogue_key(legacy.key) == legacy.key
    assert catalogue_key("not_a_feature") is None
    assert catalogue_key("(Intercept)") is None


def test_filters_narrow_and_unknown_families_are_empty(client: TestClient) -> None:
    group = run_of(client, "group_tests")
    only = client.get("/v1/runs", params={"kind": "group_tests", "source": "synthetic"})
    assert {item["kind"] for item in only.json()["items"]} == {"group_tests"}
    path = f"/v1/runs/{group['run_id']}/group-tests"
    assert client.get(path, params={"family": "nope"}).json()["items"] == []
    assert client.get(path, params={"sort": "other"}).status_code == 422
