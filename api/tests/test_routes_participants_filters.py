"""`/v1/participants` filters one by one and combined, `total` under a filter, an offset past the
end, and the detail's predictions in (repeat, fold) order whatever the stored order was."""

from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from fbgc_api.app import create_app
from fbgc_api.routes import participants
from fbgc_api.settings import ApiSettings
from fbgc_api.snapshot.model import Snapshot


@pytest.fixture(scope="module")
def client(api_settings: ApiSettings):
    with TestClient(create_app(api_settings, routers=(participants.build,))) as started:
        yield started


def page(client: TestClient, **params: object) -> dict:
    return client.get("/v1/participants", params={"limit": 100, **params}).json()


@pytest.mark.parametrize(
    ("filters", "mask"),
    [
        ({"wave": 1}, lambda p: p["wave"] == 1),
        ({"wave": 2}, lambda p: p["wave"] == 2),
        ({"wave": 3}, lambda p: p["wave"] == 3),
        ({"has_messages": False}, lambda p: ~p["has_messages"]),
        ({"has_messages": True}, lambda p: p["has_messages"]),
        ({"has_survey": False}, lambda p: ~p["has_survey"]),
        ({"has_survey": True}, lambda p: p["has_survey"]),
        (
            {"wave": 1, "gender": "F", "has_survey": False},
            lambda p: (p["wave"] == 1) & (p["gender"] == "F") & ~p["has_survey"],
        ),
    ],
)
def test_each_filter_matches_the_snapshot_and_total_counts_the_filtered_rows(
    client: TestClient, snapshot: Snapshot, filters: dict, mask
) -> None:
    people = snapshot.data.participants
    expected = people[mask(people)]
    body = page(client, **filters)
    assert body["total"] == len(expected)
    assert [item["pid"] for item in body["items"]] == list(expected["pid"])[:100]
    for name, value in filters.items():
        assert {item[name] for item in body["items"]} <= {value}


def test_a_combined_filter_narrows_every_single_one(client: TestClient) -> None:
    wave, survey = page(client, wave=1)["total"], page(client, has_survey=False)["total"]
    both = page(client, wave=1, has_survey=False)["total"]
    assert 0 < both < min(wave, survey) < 367


def test_an_offset_past_the_end_is_empty_but_keeps_the_total(client: TestClient) -> None:
    body = page(client, wave=1, offset=5000)
    assert body["items"] == [] and body["total"] == page(client, wave=1)["total"]
    assert body["offset"] == 5000
    assert page(client, offset=367)["items"] == []


def test_detail_predictions_are_sorted_by_repeat_then_fold(
    api_settings: ApiSettings, snapshot: Snapshot, nested_run_id: str
) -> None:
    run = snapshot.runs[nested_run_id]
    table = run.tables["predictions"]
    pid = str(table["pid"].iloc[0])
    scrambled = table.sort_values(["repeat", "fold"], ascending=False)
    shuffled = replace(snapshot, runs={**snapshot.runs})
    shuffled.runs[nested_run_id] = replace(run, tables={**run.tables, "predictions": scrambled})
    app = create_app(api_settings, routers=(participants.build,))
    app.state.snapshot = shuffled
    found = TestClient(app).get(f"/v1/participants/{pid}").json()["predictions"]
    nested = [(p["repeat"], p["fold"]) for p in found if p["run_id"] == nested_run_id]
    assert len(nested) == 2 and nested == sorted(nested)
    assert [p["run_id"] for p in found] == sorted(
        (p["run_id"] for p in found), key=list(snapshot.runs).index
    )
