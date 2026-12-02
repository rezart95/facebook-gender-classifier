import json

from export_catalogue import OUT, catalogue_json


def test_the_website_catalogue_is_current() -> None:
    """If this fails, run: uv run python tools/export_catalogue.py"""
    assert OUT.read_text(encoding="utf-8") == catalogue_json()


def test_the_export_carries_both_languages() -> None:
    features = json.loads(catalogue_json())["features"]
    assert len(features) == 577
    assert all(item["en"] and item["it"] for item in features)
