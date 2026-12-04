"""The OpenAPI document, as committed in api/openapi.json for the site's typed client."""

from __future__ import annotations

import json
from typing import Any

from fbgc_api.app import create_app
from fbgc_api.settings import ApiSettings


def openapi_document() -> dict[str, Any]:
    """Built without a database and without reading FBGC_API_* (a bad value there must not break
    the drift test): the schema depends on the routes, not on the data or the settings."""
    return create_app(ApiSettings.model_construct(rate_limits_enabled=False)).openapi()


def openapi_text() -> str:
    return json.dumps(openapi_document(), indent=2, ensure_ascii=False) + "\n"
