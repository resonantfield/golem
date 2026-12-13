"""The per-request trace decision and the ASGI middleware that owns the root span.

The middleware is the right owner for the root span because request headers
are read and response headers are added here, and its ``await`` of the
downstream app spans the whole response, including a streamed body.
"""

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

import structlog
from opentelemetry.semconv.attributes.http_attributes import HTTP_RESPONSE_STATUS_CODE

from golem import tracing
from golem.api.error_reply import TRACE_ID_STATE_KEY, record_in_scope_state
from golem.status import current_correlation_id
from golem.tracing import SpanAttributes, TraceMode, TracingRuntime

logger = logging.getLogger(__name__)

# Minimal ASGI type aliases, matching the correlation-id middleware.
ASGIScope = dict[str, Any]
ASGIMessage = dict[str, Any]
ASGIReceive = Callable[[], Awaitable[ASGIMessage]]
ASGISend = Callable[[ASGIMessage], Awaitable[None]]
ASGIApp = Callable[[ASGIScope, ASGIReceive, ASGISend], Awaitable[None]]

# Header names, lowercase: ASGI delivers request header names lowercased, and
# the lookup lowercases defensively for callers that build a scope by hand.
FORCE_TRACE_HEADER = "x-golem-trace"
OPENWEBUI_TASK_HEADER = "x-openwebui-task"
OPENWEBUI_CHAT_ID_HEADER = "x-openwebui-chat-id"
OPENWEBUI_MESSAGE_ID_HEADER = "x-openwebui-message-id"
TRACE_ID_RESPONSE_HEADER = "x-golem-trace-id"

CHAT_COMPLETIONS_PATH = "/v1/chat/completions"
ROOT_SPAN_NAME = "golem.request"
_FORCE_VALUES = frozenset({"1", "true"})
# A response status at or above this marks the root span as an error.
HTTP_ERROR_STATUS_FLOOR = 400

Reason = Literal["not_chat", "unavailable", "background_task", "forced", "switch_on", "switch_off"]


@dataclass(frozen=True)
class TraceDecision:
    """Whether one request is traced, and why.

    Args:
        mode: The trace project, or ``None`` when the request is not traced.
        reason: Which rule decided it.
    """

    mode: TraceMode | None
    reason: Reason


def decide_trace(
    *,
    method: str,
    path: str,
    available: bool,
    switch_on: bool,
    task_header: str | None,
    force_header: str | None,
) -> TraceDecision:
    """Decide once, at request start, whether a request is traced.

    First match wins:

    1. Not ``POST /v1/chat/completions``: not traced.
    2. Tracing not available (no endpoint): not traced.
    3. An Open WebUI background task (non-blank task header): not traced, even
       when forced.
    4. The force header is ``1`` or ``true``: traced as an eval.
    5. The runtime switch is on: traced ad hoc.
    6. Otherwise: not traced.

    Args:
        method: The HTTP method.
        path: The request path.
        available: Whether a trace endpoint is configured.
        switch_on: The runtime switch.
        task_header: The Open WebUI task header value, if sent.
        force_header: The force-trace header value, if sent.

    Returns:
        The decision.
    """
    if method != "POST" or path != CHAT_COMPLETIONS_PATH:
        return TraceDecision(mode=None, reason="not_chat")
    if not available:
        return TraceDecision(mode=None, reason="unavailable")
    if task_header is not None and task_header.strip():
        return TraceDecision(mode=None, reason="background_task")
    if force_header is not None and force_header.strip().lower() in _FORCE_VALUES:
        return TraceDecision(mode=TraceMode.EVAL, reason="forced")
    if switch_on:
        return TraceDecision(mode=TraceMode.AD_HOC, reason="switch_on")
    return TraceDecision(mode=None, reason="switch_off")


def _header(scope: ASGIScope, name: str) -> str | None:
    """Return a request header's value, matched case-insensitively.

    Args:
        scope: The ASGI HTTP scope.
        name: The lowercase header name.

    Returns:
        The first matching value, stripped, or ``None`` when absent.
    """
    wanted = name.encode("latin-1")
    for raw_name, raw_value in scope.get("headers", []):
        if raw_name.lower() == wanted:
            value: str = raw_value.decode("latin-1").strip()
            return value
    return None


class TracingMiddleware:
    """Decide whether a request is traced and, if so, own its root span.

    Pure ASGI, the same shape as the correlation-id middleware, and it must
    run inside that one so the correlation id is already bound. A traced
    request gets a root span named ``golem.request`` (the endpoint renames it
    once the topology resolves), the trace id bound into the structlog
    context for its log lines, and the trace id in an ``x-golem-trace-id``
    response header. The root span ends with ERROR status when an exception
    passes through here or the response status is 400 or above, and with OK
    otherwise; a client disconnect leaves it unset. An untraced request passes through untouched.

    Args:
        app: The downstream ASGI application.
    """

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: ASGIScope, receive: ASGIReceive, send: ASGISend) -> None:
        """Make the trace decision, then await the downstream app accordingly."""
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        app = scope.get("app")
        runtime: TracingRuntime | None = getattr(getattr(app, "state", None), "tracing", None)
        task_header = _header(scope, OPENWEBUI_TASK_HEADER)
        chat_id = _header(scope, OPENWEBUI_CHAT_ID_HEADER)
        decision = decide_trace(
            method=scope.get("method", ""),
            path=scope.get("path", ""),
            available=runtime is not None and runtime.available,
            switch_on=runtime is not None and runtime.enabled,
            task_header=task_header,
            force_header=_header(scope, FORCE_TRACE_HEADER),
        )
        if decision.reason != "not_chat":
            logger.debug(
                "trace decision",
                extra={
                    "decision": "none" if decision.mode is None else decision.mode.value,
                    "reason": decision.reason,
                    "openwebui_task": task_header,
                    "has_chat_id": chat_id is not None,
                },
            )
        if decision.mode is None or runtime is None:
            await self._app(scope, receive, send)
            return

        mode = decision.mode
        with tracing.request_trace(
            runtime.tracer_for(mode),
            mode=mode,
            max_attribute_chars=runtime.max_attribute_chars,
            name=ROOT_SPAN_NAME,
        ):
            tracing.set_attributes(
                {
                    SpanAttributes.SESSION_ID: chat_id,
                    SpanAttributes.TAG_TAGS: [mode.value],
                    "golem.trace.mode": mode.value,
                    "golem.correlation_id": current_correlation_id(),
                    "golem.openwebui.message_id": _header(scope, OPENWEBUI_MESSAGE_ID_HEADER),
                }
            )
            # Never None inside request_trace; the fallback only satisfies the type.
            trace_id = tracing.current_trace_id() or ""
            # For the unexpected-error reply, which is sent from outside this
            # middleware and so never passes _send_with_trace_id below.
            record_in_scope_state(scope, TRACE_ID_STATE_KEY, trace_id)

            async def _send_with_trace_id(message: ASGIMessage) -> None:
                if message["type"] == "http.response.start":
                    headers = list(message.get("headers", []))
                    headers.append(
                        (TRACE_ID_RESPONSE_HEADER.encode("latin-1"), trace_id.encode("latin-1"))
                    )
                    message = {**message, "headers": headers}
                    # annotate, not set_attributes: this runs in whatever
                    # context the response is sent from, where the current
                    # span may be a child of the root.
                    status = message.get("status")
                    tracing.annotate(tracing.REQUEST_SCOPE, {HTTP_RESPONSE_STATUS_CODE: status})
                    if isinstance(status, int) and status >= HTTP_ERROR_STATUS_FLOOR:
                        # An error response is a failed request even though no
                        # exception passes through here (FastAPI turned it
                        # into a reply further in).
                        tracing.mark_error(f"HTTP {status}", scope=tracing.REQUEST_SCOPE)
                await send(message)

            structlog.contextvars.bind_contextvars(trace_id=trace_id)
            try:
                await self._app(scope, receive, _send_with_trace_id)
            finally:
                structlog.contextvars.unbind_contextvars("trace_id")
