"""Keep tracebacks out of every log: an exception message can hold a pid, a traceback paths.

- `CatchUnhandled`, the innermost middleware: an exception no handler took becomes the `internal`
  500 envelope here (the class name is logged, nothing else). It never reaches Starlette's
  `ServerErrorMiddleware`, which would answer and then re-raise it to the server.
- `NoTraceback`, a filter on `uvicorn.error`: a record keeps its message but loses `exc_info`,
  and a message that is itself a traceback (Starlette passes a failed lifespan's traceback as
  text) is replaced by a fixed line. It covers what still reaches the server, e.g. a failure in
  an outer middleware or at startup.
"""

from __future__ import annotations

import logging

from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from fbgc_api.errors import internal_error_handler

SERVER_LOGGER = "uvicorn.error"
TRACEBACK = "Traceback (most recent call last)"
SUPPRESSED = "an exception occurred (traceback suppressed; see the fbgc_api log lines)"


class CatchUnhandled:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def tracked(message: Message) -> None:
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, receive, tracked)
        except Exception as error:
            response = await internal_error_handler(Request(scope), error)  # logs the class
            if not started:
                await response(scope, receive, send)


class NoTraceback(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.exc_info = record.exc_text = record.stack_info = None
        if TRACEBACK in record.getMessage():
            record.msg, record.args = SUPPRESSED, ()
        return True


def install_no_traceback() -> None:
    """Idempotent: one filter on the server's error logger, however many apps are built."""
    server = logging.getLogger(SERVER_LOGGER)
    if not any(isinstance(item, NoTraceback) for item in server.filters):
        server.addFilter(NoTraceback())
