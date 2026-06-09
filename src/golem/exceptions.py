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
    """Error communicating with a llama-server backend.

    Args:
        message: Human-readable description of the error.
        backend_name: Name of the backend that produced the error.
        status_code: HTTP status code, if applicable.
    """

    def __init__(
        self,
        message: str,
        backend_name: str,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.backend_name = backend_name
        self.status_code = status_code


class LLMTimeoutError(LLMClientError):
    """LLM request timed out.

    Args:
        message: Human-readable description of the timeout.
        backend_name: Name of the backend that timed out.
        status_code: HTTP status code, if applicable.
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

    Raised by the admission layer when repeated request-path reachability
    failures use up ``max_call_retries`` without a successful call.

    Args:
        message: Human-readable description of the exhaustion.
    """
