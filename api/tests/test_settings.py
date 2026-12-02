"""API settings: defaults, environment parsing, and a database URL that never shows."""

import pytest
from pydantic import ValidationError

from fbgc_api.settings import ApiSettings


def test_defaults_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = ApiSettings()
    assert settings.database_url is None
    assert settings.data_source == "synthetic"
    assert settings.require_readonly is True
    assert settings.trust_cloudflare is False
    assert settings.origins() == []
    assert settings.compute_workers == 2
    with pytest.raises(ValueError, match="DATABASE_URL is not set"):
        settings.url()


def test_environment_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://reader:hunter2@localhost/fbgc")
    monkeypatch.setenv("FBGC_API_ALLOWED_ORIGINS", "https://example.org, https://www.example.org")
    monkeypatch.setenv("FBGC_API_COMPUTE_WORKERS", "1")
    settings = ApiSettings()
    assert settings.url().endswith("@localhost/fbgc")
    assert settings.origins() == ["https://example.org", "https://www.example.org"]
    assert settings.compute_workers == 1
    assert "hunter2" not in repr(settings)


def test_bad_values_are_refused_without_echoing_them(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FBGC_API_DATA_SOURCE", "secret-value")
    with pytest.raises(ValidationError) as caught:
        ApiSettings()
    assert "secret-value" not in str(caught.value)


def test_fields_can_be_given_by_name() -> None:
    settings = ApiSettings(database_url="sqlite://", require_readonly=False)
    assert settings.url() == "sqlite://"
