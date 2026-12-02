"""API settings from the environment: DATABASE_URL plus FBGC_API_* variables.

DATABASE_URL is read once at startup and is never logged or echoed (a SecretStr, and
`hide_input_in_errors` keeps it out of validation messages). No origin is allowed by default:
Part 4 sets FBGC_API_ALLOWED_ORIGINS to the site's domain.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class ApiSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="FBGC_API_", hide_input_in_errors=True, frozen=True, populate_by_name=True
    )

    database_url: SecretStr | None = Field(default=None, validation_alias="DATABASE_URL")
    data_source: Literal["synthetic", "private"] = "synthetic"
    allowed_origins: str = ""
    trust_cloudflare: bool = False
    require_readonly: bool = True
    compute_workers: int = Field(default=2, ge=1, le=8)
    compute_queue: int = Field(default=8, ge=0, le=64)
    rate_limits_enabled: bool = True
    read_limit: str = "120/minute"
    group_test_limit: str = "30/minute"
    threshold_limit: str = "30/minute"
    logit_limit: str = "10/minute;200/day"
    git_commit: str = "unknown"

    def origins(self) -> list[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]

    def url(self) -> str:
        if self.database_url is None:
            raise ValueError("DATABASE_URL is not set")
        return self.database_url.get_secret_value()
