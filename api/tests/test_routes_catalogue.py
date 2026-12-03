"""`/v1/catalogue` and `/v1/traces`: every feature, filters, unknown parameters, fake traces."""

import pytest
from fastapi.testclient import TestClient

from fbgc_api.app import create_app
from fbgc_api.routes import catalogue
from fbgc_api.settings import ApiSettings


@pytest.fixture(scope="module")
def client(api_settings: ApiSettings):
    with TestClient(create_app(api_settings, routers=(catalogue.build,))) as started:
        yield started


def test_every_feature_in_display_order(client: TestClient) -> None:
    body = client.get("/v1/catalogue").json()
    assert len(body["items"]) == 577
    assert [item["display_order"] for item in body["items"]] == list(range(577))
    assert sum(family["n"] for family in body["families"]) == 577
    dictionary = next(f for f in body["families"] if f["name"] == "dictionary")
    assert dictionary == {"name": "dictionary", "origin": "2019", "n": 440}


def test_filters(client: TestClient) -> None:
    survey = client.get("/v1/catalogue", params={"origin": "survey"}).json()
    assert len(survey["items"]) == 38
    assert {item["origin"] for item in survey["items"]} == {"survey"}
    family = client.get("/v1/catalogue", params={"family": "wall_hours"}).json()
    assert len(family["items"]) == 24 and len(family["families"]) == 1


def test_unknown_or_bad_parameters_are_422(client: TestClient) -> None:
    assert client.get("/v1/catalogue", params={"colour": "red"}).status_code == 422
    assert client.get("/v1/catalogue", params={"origin": "1999"}).status_code == 422


def test_traces_are_fake_profiles(client: TestClient) -> None:
    assert client.get("/v1/traces").json() == {
        "items": [{"trace_id": "trace-fake-01", "profile_label": "fake-01"}]
    }
    trace = client.get("/v1/traces/trace-fake-01").json()
    assert trace["fake"] is True
    assert [stage["stage"] for stage in trace["stages"]][0] == "raw_html"
    missing = client.get("/v1/traces/nope")
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "not_found"
