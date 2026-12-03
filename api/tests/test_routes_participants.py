"""`/v1/participants`: order, filters, pagination bounds, values by family or keys, the detail."""

import warnings

import pytest
from fastapi.testclient import TestClient

from fbgc_api.app import create_app
from fbgc_api.routes import participants
from fbgc_api.settings import ApiSettings
from fbgc_core.catalogue import default_catalogue


@pytest.fixture(scope="module")
def client(api_settings: ApiSettings):
    with TestClient(create_app(api_settings, routers=(participants.build,))) as started:
        yield started


def test_first_page_is_ordered_by_pid_without_values(client: TestClient) -> None:
    body = client.get("/v1/participants").json()
    assert body["total"] == 367 and body["limit"] == 50 and body["offset"] == 0
    pids = [item["pid"] for item in body["items"]]
    assert pids == sorted(pids) and len(pids) == 50
    assert body["items"][0]["values"] == {}


def test_filters_and_pagination(client: TestClient) -> None:
    men = client.get("/v1/participants", params={"gender": "M", "limit": 100}).json()
    assert {item["gender"] for item in men["items"]} == {"M"}
    last = client.get("/v1/participants", params={"offset": 360, "limit": 100}).json()
    assert len(last["items"]) == 7
    train = client.get("/v1/participants", params={"split_2019": "train"}).json()
    assert {item["split_2019"] for item in train["items"]} == {"train"}


@pytest.mark.parametrize(
    "params",
    [{"limit": 0}, {"limit": 101}, {"offset": -1}, {"gender": "X"}, {"page": 2}],
)
def test_bad_parameters_are_422(client: TestClient, params: dict) -> None:
    response = client.get("/v1/participants", params=params)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


def test_values_by_keys_or_family(client: TestClient) -> None:
    keys = client.get("/v1/participants", params={"keys": "msg_count,msg_chars_mean"}).json()
    assert set(keys["items"][0]["values"]) == {"msg_count", "msg_chars_mean"}
    family = client.get("/v1/participants", params={"family": "wall_hours", "limit": 1}).json()
    assert len(family["items"][0]["values"]) == 24
    both = client.get("/v1/participants", params={"family": "wall", "keys": "msg_count"})
    assert both.status_code == 422
    unknown = client.get("/v1/participants", params={"keys": "msg_count,nope"})
    assert unknown.json()["error"]["code"] == "unknown_feature"
    too_many = ",".join(["msg_count"] * 51)
    assert client.get("/v1/participants", params={"keys": too_many}).status_code == 422


def test_detail_groups_values_and_lists_predictions(client: TestClient, nested_run_id: str) -> None:
    labelled = client.get("/v1/participants", params={"gender": "F", "limit": 1}).json()
    pid = labelled["items"][0]["pid"]
    body = client.get(f"/v1/participants/{pid}").json()
    assert body["pid"] == pid
    assert sum(len(values) for values in body["values"].values()) == 577
    nested = [p for p in body["predictions"] if p["run_id"] == nested_run_id]
    assert sorted(p["repeat"] for p in nested) == [0, 1]
    assert all(p["fold"] is not None for p in nested)
    assert client.get("/v1/participants/S999999").status_code == 404


def test_a_repeated_key_is_served_once_without_a_warning(client: TestClient) -> None:
    key = default_catalogue().keys()[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        body = client.get("/v1/participants", params={"keys": f"{key},{key}", "limit": 1}).json()
    assert "error" not in body, body
    assert list(body["items"][0]["values"]) == [key]
