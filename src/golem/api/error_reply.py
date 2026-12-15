"""The error replies Golem's exception handlers write, in one shape.

Every reply here has the OpenAI error body, ``{"error": {...}}``
(:class:`~golem.api.models.ErrorResponse`):

- a request Golem cannot run (:class:`~golem.exceptions.ModelNotFoundError`,
  :class:`~golem.exceptions.InvalidRequestError`): 404 or 400;
- a request body that fails validation (FastAPI's ``RequestValidationError``):
  400, naming the fields and never echoing the input;
- an unexpected failure: 500, with the request's ids on it.

Starlette's own replies (404 for an unknown path, 405) are not written here
and keep their ``{"detail": ...}`` body. The reply to a run that fails for an
expected reason is built by :mod:`golem.api.failures`.

About the ids on the unexpected-failure reply: an exception that leaves a
route passes the correlation-id and tracing middlewares on its way out and is
answered by Starlette's outermost ``ServerErrorMiddleware``. That reply is
sent through the server's own ``send``, outside both middlewares' send
wrappers, so it carries neither ``x-request-id`` nor ``x-golem-trace-id``
unless the handler adds them. The two middlewares therefore record their id in
the ASGI scope state when the request starts, under the keys defined here, and
the handler reads them back. The handler is registered for ``Exception``,
which FastAPI hands to ``ServerErrorMiddleware``; that middleware sends the
handler's reply and then re-raises the exception, so the server still logs it.
The other handlers run inside both middlewares, whose send wrappers add the
ids as on any reply.
"""

import logging
from collections.abc import Mapping, MutableMapping
from typing import Any

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.requests import Request

from golem.api.failures import FailureKind, PublicFailure, failure_response
from golem.api.models import ErrorDetail, ErrorResponse
from golem.exceptions import InvalidRequestError, ModelNotFoundError

logger = logging.getLogger(__name__)

# Keys in the ASGI scope's ``state`` mapping. Defined once, here, and used by
# the middleware that writes each id and by the handler that reads it.
CORRELATION_ID_STATE_KEY = "golem_correlation_id"
TRACE_ID_STATE_KEY = "golem_trace_id"

REQUEST_ID_HEADER = "x-request-id"
TRACE_ID_HEADER = "x-golem-trace-id"

_INVALID_REQUEST_TYPE = "invalid_request_error"
_INVALID_REQUEST_CODE = "invalid_request"
_MODEL_NOT_FOUND_CODE = "model_not_found"
_HTTP_BAD_REQUEST = 400
_HTTP_NOT_FOUND = 404

# How many validation errors the reply names; the rest are dropped.
_MAX_VALIDATION_ERRORS = 3
# The field named for an error about the body as a whole (for example a body
# that is not JSON).
_BODY_FIELD = "body"

_UNEXPECTED_FAILURE = PublicFailure(
    kind=FailureKind.INTERNAL_ERROR, http_status=500, error_type="server_error"
)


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


def _error_reply(status: int, *, message: str, param: str | None, code: str) -> JSONResponse:
    """Build an ``invalid_request_error`` reply in the OpenAI error shape."""
    body = ErrorResponse(
        error=ErrorDetail(message=message, type=_INVALID_REQUEST_TYPE, param=param, code=code)
    )
    return JSONResponse(status_code=status, content=body.model_dump())


async def request_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Build the reply for a request Golem cannot run.

    Registered for :class:`~golem.exceptions.ModelNotFoundError` (404, code
    ``model_not_found``, param ``model``) and
    :class:`~golem.exceptions.InvalidRequestError` (400, code
    ``invalid_request``, the exception's own param). The message is the
    exception's, which Golem wrote.

    Args:
        request: The refused request.
        exc: The exception the route raised.

    Returns:
        The JSON error reply.
    """
    if isinstance(exc, ModelNotFoundError):
        return _error_reply(
            _HTTP_NOT_FOUND, message=exc.message, param="model", code=_MODEL_NOT_FOUND_CODE
        )
    if isinstance(exc, InvalidRequestError):
        return _error_reply(
            _HTTP_BAD_REQUEST, message=exc.message, param=exc.param, code=_INVALID_REQUEST_CODE
        )
    # Unreachable while the handler is registered only for the two types above.
    return failure_response(_UNEXPECTED_FAILURE)


def _field_of(error: Mapping[str, Any]) -> str:  # noqa: ANN401 -- pydantic error dicts are untyped
    """Return the request field a validation error is about, as a dotted path.

    The leading ``body`` location part is dropped. An error about the body as
    a whole is named ``body``; that includes a body that is not JSON, whose
    location holds a character offset, not a field.

    Args:
        error: One entry of ``RequestValidationError.errors()``.

    Returns:
        The field path, for example ``model`` or ``messages.0``.
    """
    loc = error.get("loc") or ()
    parts = [str(part) for part in loc]
    if parts and parts[0] == _BODY_FIELD:
        parts = parts[1:]
    if not parts or error.get("type") == "json_invalid":
        return _BODY_FIELD
    return ".".join(parts)


async def validation_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Build the reply for a request body that fails validation.

    Status 400, code ``invalid_request``. The message names the field and the
    problem for up to three errors, joined with ``; ``, and ``param`` is the
    first field. Only each error's location and message are used: the request
    input, which FastAPI's default reply echoes back, is never included.

    Args:
        request: The invalid request.
        exc: FastAPI's ``RequestValidationError``.

    Returns:
        The JSON error reply.
    """
    errors: list[Mapping[str, Any]] = (  # noqa: ANN401 -- pydantic error dicts are untyped
        list(exc.errors()) if isinstance(exc, RequestValidationError) else []
    )
    named = [(_field_of(error), str(error.get("msg", "invalid"))) for error in errors]
    named = named[:_MAX_VALIDATION_ERRORS]
    if not named:
        return _error_reply(
            _HTTP_BAD_REQUEST,
            message="The request is not valid.",
            param=None,
            code=_INVALID_REQUEST_CODE,
        )
    return _error_reply(
        _HTTP_BAD_REQUEST,
        message="; ".join(f"{field}: {problem}" for field, problem in named),
        param=named[0][0],
        code=_INVALID_REQUEST_CODE,
    )


async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Build the 500 reply for an unexpected error, with the known ids added.

    The body is the OpenAI error shape with type ``server_error`` and code
    ``internal_error``; nothing of the exception is in it. ``x-request-id``
    and ``x-golem-trace-id`` are added when the matching id was recorded in
    the scope state and is usable as a header value; otherwise the header is
    omitted. Does no I/O (it does not log: the server logs the re-raised
    exception) and awaits nothing.

    Args:
        request: The failed request.
        exc: The exception that left the app. It is not handled here:
            ``ServerErrorMiddleware`` re-raises it after sending this reply.

    Returns:
        The JSON 500 reply.
    """
    response = failure_response(_UNEXPECTED_FAILURE)
    state = request.scope.get("state")
    if isinstance(state, MutableMapping):
        for header, key in (
            (REQUEST_ID_HEADER, CORRELATION_ID_STATE_KEY),
            (TRACE_ID_HEADER, TRACE_ID_STATE_KEY),
        ):
            value = _usable_header_value(state.get(key))
            if value is not None:
                response.headers[header] = value
    return response
