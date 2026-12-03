"""Server logs: uvicorn's access logger is silenced, and the run command's logging config.

Uvicorn's access line holds the client IP, the concrete path and the query string, so it is
dropped even if `--no-access-log` is forgotten. `api/logging.json` (`--log-config`) gives the
`fbgc_api` loggers a handler: one line per request, method, route template, status, duration.
"""

import json
import logging
import subprocess
import sys
from pathlib import Path

import pytest

from fbgc_api.app import create_app
from fbgc_api.guards.unhandled import DropAll
from fbgc_api.settings import ApiSettings

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "api" / "logging.json"
ACCESS_ARGS = ("198.51.100.7:5000", "GET", "/v1/participants/S001?keys=x", "1.1", 200)

RUN_WITH_THE_CONFIG = """
import json, logging, logging.config, sys
logging.config.dictConfig(json.loads(open(sys.argv[1], encoding="utf-8").read()))
logging.getLogger("fbgc_api.access").info("%s %s %d %.1fms", "GET", "/v1/meta", 200, 1.0)
logging.getLogger("uvicorn.access").info('%s - "%s %s HTTP/%s" %d', *json.loads(sys.argv[2]))
try:
    raise KeyError("P" + "012")
except KeyError:
    logging.getLogger("uvicorn.error").exception("boom")
logging.getLogger("fbgc_api.debugging").debug("hidden below INFO")
"""


def test_uvicorn_access_lines_are_dropped(caplog: pytest.LogCaptureFixture) -> None:
    create_app(ApiSettings(rate_limits_enabled=False))
    create_app(ApiSettings(rate_limits_enabled=False))
    access = logging.getLogger("uvicorn.access")
    assert sum(isinstance(item, DropAll) for item in access.filters) == 1
    with caplog.at_level(logging.DEBUG):
        access.info('%s - "%s %s HTTP/%s" %d', *ACCESS_ARGS)
    assert [r for r in caplog.records if r.name == "uvicorn.access"] == []


def test_the_run_command_logging_config() -> None:
    result = subprocess.run(
        [sys.executable, "-c", RUN_WITH_THE_CONFIG, str(CONFIG), json.dumps(ACCESS_ARGS)],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    lines = result.stderr.splitlines()
    assert lines[0].endswith(" INFO fbgc_api.access GET /v1/meta 200 1.0ms"), lines
    assert lines[1].endswith(" ERROR uvicorn.error boom"), lines
    assert len(lines) == 2, lines  # no access line, no traceback, nothing below INFO
    assert "198.51.100.7" not in result.stderr and "Traceback" not in result.stderr
    assert result.stdout == ""
