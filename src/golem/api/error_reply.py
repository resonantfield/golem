"""The reply to an unexpected failure, with the request's ids on it.

An exception that leaves a route passes the correlation-id and tracing
middlewares on its way out and is answered by Starlette's outermost
``ServerErrorMiddleware``. That reply is sent through the server's own
``send``, outside both middlewares' send wrappers, so it carries neither
``x-request-id`` nor ``x-golem-trace-id`` unless the handler adds them.

The two middlewares therefore record their id in the ASGI scope state when the
request starts, under the keys defined here, and the handler reads them back.
The handler is registered for ``Exception``, which FastAPI hands to
``ServerErrorMiddleware``; that middleware sends the handler's reply and then
re-raises the exception, so the server still logs it.
"""

from collections.abc import MutableMapping
from typing import Any

from starlette.requests import Request
from starlette.responses import PlainTextResponse

# Keys in the ASGI scope's ``state`` mapping. Defined once, here, and used by
# the middleware that writes each id and by the handler that reads it.
CORRELATION_ID_STATE_KEY = "golem_correlation_id"
TRACE_ID_STATE_KEY = "golem_trace_id"

REQUEST_ID_HEADER = "x-request-id"
TRACE_ID_HEADER = "x-golem-trace-id"

# The reply Starlette's ServerErrorMiddleware sends when no handler is
# installed; the handler reproduces it exactly and only adds headers.
_BODY = "Internal Server Error"
_STATUS = 500


def record_in_scope_state(scope: MutableMapping[str, Any], key: str, value: str) -> None:
    """Record a request id in the ASGI scope state.

    Creates the ``state`` mapping when the server did not provide one. A
    ``state`` that is present but not a mapping is left alone.

    Args:
        scope: The ASGI HTTP scope.
        key: One of the state keys defined in this module.
        value: The id to record.
    """
    state = scope.setdefault("state", {})
    if isinstance(state, MutableMapping):
        state[key] = value


def _usable_header_value(value: object) -> str | None:
    """Return an id as a header value, or ``None`` when it cannot be one.

    A header value must be a non-empty string of visible latin-1 characters;
    anything else is dropped rather than risking an encode error or a
    malformed header in the error path.

    Args:
        value: Whatever the scope state held under an id key.

    Returns:
        The value when it is safe to send, else ``None``.
    """
    if not isinstance(value, str) or not value:
        return None
    if all(0x20 <= ord(ch) <= 0xFF and ord(ch) != 0x7F for ch in value):
        return value
    return None


async def unexpected_error_handler(request: Request, exc: Exception) -> PlainTextResponse:
    """Build the 500 reply for an unexpected error, with the known ids added.

    The status, body and content type are those of Starlette's default error
    reply. ``x-request-id`` and ``x-golem-trace-id`` are added when the
    matching id was recorded in the scope state and is usable as a header
    value; otherwise the header is omitted. Does no I/O (it does not log:
    the server logs the re-raised exception) and awaits nothing.

    Args:
        request: The failed request.
        exc: The exception that left the app. It is not handled here:
            ``ServerErrorMiddleware`` re-raises it after sending this reply.

    Returns:
        The plain-text 500 reply.
    """
    state = request.scope.get("state")
    headers: dict[str, str] = {}
    if isinstance(state, MutableMapping):
        for header, key in (
            (REQUEST_ID_HEADER, CORRELATION_ID_STATE_KEY),
            (TRACE_ID_HEADER, TRACE_ID_STATE_KEY),
        ):
            value = _usable_header_value(state.get(key))
            if value is not None:
                headers[header] = value
    return PlainTextResponse(_BODY, status_code=_STATUS, headers=headers)
