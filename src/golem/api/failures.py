"""What a caller may be told about a failed run.

A run can fail for reasons the caller can act on (the conversation is too long,
the model server is down) and for reasons it cannot. This module maps the
exception that ended a run to one of a small set of public failure kinds and
renders each kind as fixed text: a JSON error in the OpenAI shape for a reply
that has not started, and a chat message for a stream that has.

No backend text ever reaches a caller. The exception message and the backend's
error body stay in the logs and traces; every text here is a constant of this
module, filled in with at most the upstream status code and the request id.
Keeping the texts in one place also lets a later history clean-up recognize
them.
"""

import logging
from enum import StrEnum
from typing import Final, Literal

import httpx
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from golem import tracing
from golem.api.models import ErrorDetail, ErrorResponse
from golem.exceptions import (
    BackendsExhaustedError,
    DeadlineExceededError,
    LLMClientError,
    LLMStallError,
    LLMTimeoutError,
)

logger = logging.getLogger(__name__)

ErrorType = Literal["invalid_request_error", "server_error"]


class FailureKind(StrEnum):
    """The public kinds of a failed run. The value is the reply's ``code``."""

    CONTEXT_LENGTH_EXCEEDED = "context_length_exceeded"
    BACKEND_TIMEOUT = "backend_timeout"
    BACKEND_REJECTED = "backend_rejected"
    BACKEND_ERROR = "backend_error"
    BACKEND_UNAVAILABLE = "backend_unavailable"
    INTERNAL_ERROR = "internal_error"


class PublicFailure(BaseModel):
    """What a caller may be told about a failed run.

    Args:
        kind: The failure kind.
        http_status: The status of the reply when nothing has been sent yet.
        error_type: The OpenAI error ``type``.
        param: The request field at fault, when there is one.
        upstream_status: The HTTP status the backend answered with, when known.
    """

    model_config = ConfigDict(frozen=True)

    kind: FailureKind
    http_status: int
    error_type: ErrorType
    param: str | None = None
    upstream_status: int | None = None


# The exceptions a run is expected to end with when a backend fails. The
# blocking route answers these with a classified reply; anything else is a bug
# and takes the unexpected-error path.
RUN_FAILURE_TYPES: Final[tuple[type[Exception], ...]] = (
    LLMClientError,
    BackendsExhaustedError,
    DeadlineExceededError,
    httpx.RequestError,
)

# Substrings of a backend's 400 body that mean the prompt did not fit the
# context window, matched case-insensitively. Lowercase. The one marker is
# vLLM's; add llama-server's here once a real body has been captured.
CONTEXT_LENGTH_MARKERS: Final[tuple[str, ...]] = ("maximum context length",)

_HTTP_BAD_REQUEST: Final = 400
_HTTP_SERVER_ERROR_FLOOR: Final = 500

_MESSAGES: Final[dict[FailureKind, str]] = {
    FailureKind.CONTEXT_LENGTH_EXCEEDED: "The request is longer than the model's context window.",
    FailureKind.BACKEND_TIMEOUT: "The model server did not respond in time.",
    FailureKind.BACKEND_REJECTED: "The model server rejected the request{status}.",
    FailureKind.BACKEND_ERROR: "The model server failed{status}.",
    FailureKind.BACKEND_UNAVAILABLE: "The model server is unavailable.",
    FailureKind.INTERNAL_ERROR: "Something went wrong inside Golem.",
}
_MESSAGE_STATUS: Final = " (upstream status {status})"

_CHAT_TEXTS: Final[dict[FailureKind, str]] = {
    FailureKind.CONTEXT_LENGTH_EXCEEDED: (
        "I could not answer this. The conversation is longer than this model can read. "
        "Please start a new chat or shorten your message."
    ),
    FailureKind.BACKEND_TIMEOUT: (
        "The model took too long to respond, so I stopped waiting. Please try again. "
        "If this keeps happening, it may be time to buy a new GPU."
    ),
    FailureKind.BACKEND_REJECTED: (
        "The model server would not accept this request{status}. Sending it again will "
        "probably fail the same way. Please pass the reference below to whoever runs "
        "this server."
    ),
    FailureKind.BACKEND_ERROR: (
        "The model server hit an error of its own{status}. Please try again in a minute. "
        "If it keeps failing, pass the reference below to whoever runs this server."
    ),
    FailureKind.BACKEND_UNAVAILABLE: (
        "The model server cannot be reached right now. It may be restarting or busy. "
        "Please try again in a minute."
    ),
    FailureKind.INTERNAL_ERROR: (
        "Something went wrong inside Golem. Please try again. If it keeps failing, "
        "pass the reference below to whoever runs this server."
    ),
}
_CHAT_STATUS: Final = " (it answered {status})"
_REFERENCE: Final = "\n\nReference: {request_id}"


def _is_context_length(body: str | None) -> bool:
    """Return whether a backend error body carries a context-length marker.

    A substring match, not a JSON parse: the body is cut at a fixed length and
    may not be valid JSON.

    Args:
        body: The truncated backend body, if one was kept.

    Returns:
        ``True`` when a known marker is present.
    """
    if not body:
        return False
    lowered = body.lower()
    return any(marker in lowered for marker in CONTEXT_LENGTH_MARKERS)


def classify_failure(exc: BaseException) -> PublicFailure:
    """Map the exception that ended a run to a public failure.

    Total and never raises. Timeout and stall are checked first because they
    subclass ``LLMClientError`` and carry no status; then the status rules;
    then the unavailable group; anything else is an internal error.

    Args:
        exc: The exception that ended the run.

    Returns:
        The public failure.
    """
    if isinstance(exc, LLMTimeoutError | LLMStallError):
        return PublicFailure(
            kind=FailureKind.BACKEND_TIMEOUT, http_status=504, error_type="server_error"
        )
    if isinstance(exc, LLMClientError):
        status = exc.status_code
        if status == _HTTP_BAD_REQUEST and _is_context_length(exc.response_body):
            return PublicFailure(
                kind=FailureKind.CONTEXT_LENGTH_EXCEEDED,
                http_status=400,
                error_type="invalid_request_error",
                param="messages",
                upstream_status=status,
            )
        if status is not None and _HTTP_BAD_REQUEST <= status < _HTTP_SERVER_ERROR_FLOOR:
            kind = FailureKind.BACKEND_REJECTED
        else:
            kind = FailureKind.BACKEND_ERROR
        return PublicFailure(
            kind=kind, http_status=502, error_type="server_error", upstream_status=status
        )
    if isinstance(exc, BackendsExhaustedError | DeadlineExceededError | httpx.RequestError):
        return PublicFailure(
            kind=FailureKind.BACKEND_UNAVAILABLE, http_status=503, error_type="server_error"
        )
    return PublicFailure(
        kind=FailureKind.INTERNAL_ERROR, http_status=500, error_type="server_error"
    )


def _render(template: str, status_template: str, upstream_status: int | None) -> str:
    """Fill a text's optional status clause, or drop it when no status is known."""
    clause = "" if upstream_status is None else status_template.format(status=upstream_status)
    return template.format(status=clause)


def failure_message(failure: PublicFailure) -> str:
    """Return the JSON ``message`` for a failure, written for programs.

    Args:
        failure: The public failure.

    Returns:
        The fixed message, with the upstream status where the kind has one.
    """
    return _render(_MESSAGES[failure.kind], _MESSAGE_STATUS, failure.upstream_status)


def failure_chat_text(failure: PublicFailure, request_id: str | None) -> str:
    """Return the chat text for a failure, written for a person reading a stream.

    Args:
        failure: The public failure.
        request_id: The request's full correlation id, or ``None`` (or empty)
            when none is known; the reference line is then omitted.

    Returns:
        The fixed text, followed by a blank line and ``Reference: <id>`` when an
        id is known.
    """
    text = _render(_CHAT_TEXTS[failure.kind], _CHAT_STATUS, failure.upstream_status)
    if request_id:
        text += _REFERENCE.format(request_id=request_id)
    return text


def failure_response(failure: PublicFailure) -> JSONResponse:
    """Build the JSON error reply for a failure, in the OpenAI error shape.

    Args:
        failure: The public failure.

    Returns:
        The reply, with the failure's HTTP status.
    """
    body = ErrorResponse(
        error=ErrorDetail(
            message=failure_message(failure),
            type=failure.error_type,
            param=failure.param,
            code=failure.kind.value,
        )
    )
    return JSONResponse(status_code=failure.http_status, content=body.model_dump())


def log_run_failed(exc: Exception, failure: PublicFailure) -> None:
    """Log one ERROR line for a run that ended in a classified failure.

    Carries the kind, the exception type, the backend name and the upstream
    status when known, and the traceback. The exception message (which may
    hold backend text) reaches the log through the traceback only.

    Args:
        exc: The exception that ended the run.
        failure: Its classification.
    """
    logger.error(
        "run failed",
        exc_info=exc,
        extra={
            "failure_kind": failure.kind.value,
            "exception_type": type(exc).__name__,
            "backend": exc.backend_name if isinstance(exc, LLMClientError) else None,
            "upstream_status": failure.upstream_status,
        },
    )


def mark_failure_on_root(failure: PublicFailure) -> None:
    """Record a failure's kind on the request's root span. No-op when untraced.

    Sets ``golem.failure.kind`` and, only when the backend's status is known,
    ``golem.failure.upstream_status``.

    Args:
        failure: The public failure.
    """
    tracing.annotate(
        tracing.REQUEST_SCOPE,
        {
            "golem.failure.kind": failure.kind.value,
            "golem.failure.upstream_status": failure.upstream_status,
        },
    )
