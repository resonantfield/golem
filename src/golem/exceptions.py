"""Typed exception hierarchy for Golem.

All exceptions carry a ``message`` string attribute. This makes
structured logging and error reporting uniform across the codebase.
"""


class GolemError(Exception):
    """Base exception for all Golem errors.

    Args:
        message: Human-readable description of the error.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ConfigurationError(GolemError):
    """Invalid or missing configuration.

    Args:
        message: Human-readable description of the configuration error.
    """


class LLMClientError(GolemError):
    """Error communicating with an LLM backend.

    Args:
        message: Human-readable description of the error.
        backend_name: Name of the backend that produced the error.
        status_code: HTTP status code, if applicable.
        response_body: The backend's error body, truncated by the client, when
            the backend answered with an error status or reported an error
            inside a stream. It is backend text: for logs, traces and
            classification only, never for a caller.
    """

    def __init__(
        self,
        message: str,
        backend_name: str,
        status_code: int | None = None,
        *,
        response_body: str | None = None,
    ) -> None:
        super().__init__(message)
        self.backend_name = backend_name
        self.status_code = status_code
        self.response_body = response_body


class LLMTimeoutError(LLMClientError):
    """LLM request timed out.

    Args:
        message: Human-readable description of the timeout.
        backend_name: Name of the backend that timed out.
        status_code: HTTP status code, if applicable.
    """


class LLMStallError(LLMClientError):
    """A streaming LLM call went silent past the stall timeout.

    Raised by the streaming client path when the gap since the last SSE event
    exceeds the configured stall threshold. This is a liveness bound, not a
    duration bound: a healthy multi-minute generation that keeps emitting tokens
    never trips it. Carries a structured payload (mirroring the ``_status_error``
    pattern) so the admission layer and logs can reason about the stall.

    Args:
        message: Human-readable description of the stall.
        backend_name: The backend whose stream went silent.
        seconds_since_last_event: The silent gap that tripped the threshold.
        events_received: Number of SSE events received before the stall.
        chars_aggregated: Characters aggregated (content plus reasoning) so far.
    """

    def __init__(
        self,
        message: str,
        backend_name: str,
        *,
        seconds_since_last_event: float,
        events_received: int,
        chars_aggregated: int,
    ) -> None:
        super().__init__(message, backend_name)
        self.seconds_since_last_event = seconds_since_last_event
        self.events_received = events_received
        self.chars_aggregated = chars_aggregated


class LLMIncompleteStreamError(LLMClientError):
    """A streaming LLM call ended without saying it was finished.

    Raised by the streaming client path when the stream closes with neither a
    ``finish_reason`` nor the ``[DONE]`` sentinel, so the text received may be
    a fragment of the reply.

    Args:
        message: Human-readable description of the incomplete stream.
        backend_name: The backend whose stream ended early.
        events_received: Number of SSE events received before the stream ended.
        chars_aggregated: Characters aggregated (content plus reasoning) so far.
    """

    def __init__(
        self,
        message: str,
        backend_name: str,
        *,
        events_received: int,
        chars_aggregated: int,
    ) -> None:
        super().__init__(message, backend_name)
        self.events_received = events_received
        self.chars_aggregated = chars_aggregated


class InvalidRequestError(GolemError):
    """A chat request Golem cannot run, for a reason the caller can fix.

    Answered with HTTP 400 in the OpenAI error shape.

    Args:
        message: The message the caller is shown. Written by Golem; it must
            not carry request content.
        param: The request field the error is about, when there is one.
    """

    def __init__(self, message: str, *, param: str | None = None) -> None:
        super().__init__(message)
        self.param = param


class ModelNotFoundError(GolemError):
    """The request's ``model`` names no topology.

    Answered with HTTP 404 in the OpenAI error shape.

    Args:
        message: The message the caller is shown.
    """


class NoCapableBackendError(GolemError):
    """No backend matches the required capabilities.

    Args:
        message: Human-readable description of the error.
    """


class ToolNotFoundError(GolemError):
    """Requested tool is not registered.

    Args:
        message: Human-readable description of the error.
    """


class DuplicateToolError(GolemError):
    """Tool with this name is already registered.

    Args:
        message: Human-readable description of the error.
    """


class ToolExecutionError(GolemError):
    """A tool raised an exception during execution.

    Args:
        message: Human-readable description of the error.
    """


class BudgetExhaustedError(GolemError):
    """Request exceeded its resource budget (tokens, calls, or time).

    Args:
        message: Human-readable description of the error.
    """


class DeadlineExceededError(GolemError):
    """A research call could not acquire a backend slot before its deadline.

    Raised by the admission layer when the wall-clock deadline passes while a
    call is waiting for a free slot. Contention alone never raises this; only
    the deadline does.

    Args:
        message: Human-readable description of the deadline expiry.
    """


class BackendsExhaustedError(GolemError):
    """Every candidate backend failed to answer within the retry budget.

    Raised by the admission layer when request-path failures (an unreachable
    backend, a call timeout, or a stream stall) use up ``max_call_retries``
    attempts without a successful call.

    Args:
        message: Human-readable description of the exhaustion.
    """
