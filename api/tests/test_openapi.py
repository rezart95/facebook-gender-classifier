"""The committed api/openapi.json matches the app; `fbgc api openapi` writes it."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from fbgc_api.openapi_doc import openapi_document, openapi_text
from fbgc_pipeline.cli import app

REPO = Path(__file__).resolve().parents[2]
COMMITTED = REPO / "api" / "openapi.json"


def test_the_committed_document_matches_the_app() -> None:
    assert COMMITTED.read_text(encoding="utf-8") == openapi_text(), (
        "api/openapi.json is stale: run `uv run fbgc api openapi` and commit it"
    )


def test_every_route_is_documented_with_the_error_envelope() -> None:
    document = openapi_document()
    assert len(document["paths"]) == 24
    logit = document["paths"]["/v1/compute/logit"]["post"]
    assert logit["requestBody"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/LogitRequest"
    }
    assert logit["responses"]["422"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/ErrorEnvelope"
    }
    assert "examples" in document["components"]["schemas"]["LogitRequest"]


def test_the_cli_writes_the_document(tmp_path: Path) -> None:
    out = tmp_path / "openapi.json"
    result = CliRunner().invoke(app, ["api", "openapi", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert out.read_text(encoding="utf-8") == openapi_text()


def test_the_document_ignores_the_api_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = openapi_text()
    monkeypatch.setenv("FBGC_API_COMPUTE_WORKERS", "not-a-number")
    monkeypatch.setenv("FBGC_API_RATE_LIMITS_ENABLED", "maybe")
    monkeypatch.setenv("FBGC_API_GIT_COMMIT", "from-the-environment")
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://x:y@db.example.org/z")
    assert openapi_text() == expected == COMMITTED.read_text(encoding="utf-8")
