"""The ambient tracing API used at every span seam.

One :class:`~contextvars.ContextVar` holds the active trace frame for the
current request, or ``None``. A value set at request start is visible in graph
nodes, gathered workers, tool calls (including a thread hop), the SSE generator
and the LLM client's streaming loop, because each of those runs in a copy of
the request's context. Propagation is downward only: a frame set inside a
block is not visible to siblings or to the parent.

The one upward channel is :func:`annotate`, which works because a span is a
shared object: a descendant sets attributes on a span an ancestor registered
under a scope name.

When no trace is active every function here returns immediately without
calling OpenTelemetry, so an untraced request builds no span. Call sites must
also avoid building attribute payloads for an untraced request: guard with
``if sp is not None:`` or :func:`is_active`.
"""

import asyncio
import json
import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, replace
from types import TracebackType
from typing import Any

from openinference.semconv.trace import (
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import Span, StatusCode, Tracer, format_trace_id, set_span_in_context

from golem.tracing.attributes import TRUNCATION_COUNT, AttributeValue, truncate
from golem.tracing.runtime import TraceMode

logger = logging.getLogger(__name__)

# OpenInference span kind values, re-exported so call sites need one import.
AGENT: str = OpenInferenceSpanKindValues.AGENT.value
CHAIN: str = OpenInferenceSpanKindValues.CHAIN.value
LLM: str = OpenInferenceSpanKindValues.LLM.value
TOOL: str = OpenInferenceSpanKindValues.TOOL.value

# How much of a failed tool's error text becomes its span's status description.
_TOOL_ERROR_DESCRIPTION_CHARS = 200
# The description for a failed tool result that carries no error text.
_TOOL_FAILED = "tool failed"

REQUEST_SCOPE = "request"
CANCELLED = "golem.cancelled"
# Set on the root span when the client went away mid-stream. A span carrying it
# is not given OK status: the response block returns normally on a disconnect,
# but the run was abandoned, not completed.
CLIENT_DISCONNECTED = "golem.client_disconnected"

# The attribute key each label is emitted under. A label key always ends in a
# component that says what the value is, so no label is also a namespace
# (``golem.round.number`` sits beside ``golem.round.subtasks``).
ROUND_NUMBER = "golem.round.number"
SUBTASK_ID = "golem.subtask.id"
SUBTASK_LABEL = "golem.subtask.label"
PHASE = "golem.phase"

LabelValue = str | int | bool
Attributes = Mapping[str, AttributeValue | None]


@dataclass(frozen=True)
class _Frame:
    """The tracing state visible at one point of a traced request.

    Args:
        tracer: The tracer of the request's project.
        mode: Which project the trace belongs to.
        max_attribute_chars: The per-attribute size cap.
        current: The span new child spans are parented to.
        labels: Attribute keys and values every span opened beneath this
            point carries.
        scopes: Spans registered by name, for :func:`annotate`.
    """

    tracer: Tracer
    mode: TraceMode
    max_attribute_chars: int
    current: Span
    labels: Mapping[str, LabelValue]
    scopes: Mapping[str, Span]


_FRAME: ContextVar[_Frame | None] = ContextVar("golem_trace_frame", default=None)


def _apply(target: Span, attributes: Attributes, limit: int) -> None:
    """Set attributes on a span through the size cap, flagging any truncation.

    Args:
        target: The span to set the attributes on.
        attributes: The attributes; ``None`` values are skipped.
        limit: The per-attribute size cap.
    """
    truncated = 0
    for key, value in attributes.items():
        if value is None:
            continue
        if isinstance(value, str):
            value, cut = truncate(value, limit)
            truncated += cut
        elif not isinstance(value, bool | int | float):
            items: list[str] = []
            for item in value:
                capped, cut = truncate(item, limit)
                truncated += cut
                items.append(capped)
            value = items
        target.set_attribute(key, value)
    if truncated:
        # The SDK span exposes what is already set; any other span type (a
        # non-recording one) has nothing to count from.
        existing = target.attributes if isinstance(target, ReadableSpan) else None
        previous = existing.get(TRUNCATION_COUNT, 0) if existing is not None else 0
        target.set_attribute(
            TRUNCATION_COUNT, (previous if isinstance(previous, int) else 0) + truncated
        )


def _ended_normally_unmarked(sp: Span) -> bool:
    """Return whether a span leaving its block normally should be given OK.

    Args:
        sp: The span about to end.

    Returns:
        ``True`` when the status is still unset and the span is not marked as
        abandoned by a client disconnect. ``False`` for a span type that does
        not expose its status (a non-recording span).
    """
    if not isinstance(sp, ReadableSpan):
        return False
    if sp.status.status_code is not StatusCode.UNSET:
        return False
    return not (sp.attributes or {}).get(CLIENT_DISCONNECTED, False)


def _capped(attributes: Attributes | None, limit: int) -> dict[str, AttributeValue]:
    """Return event attributes with string values cut to the size cap.

    Args:
        attributes: The attributes; ``None`` values are skipped.
        limit: The per-attribute size cap.

    Returns:
        A plain dict ready to hand to OpenTelemetry.
    """
    out: dict[str, AttributeValue] = {}
    for key, value in (attributes or {}).items():
        if value is None:
            continue
        out[key] = truncate(value, limit)[0] if isinstance(value, str) else value
    return out


class _SpanScope:
    """Context manager that runs one span for the duration of a block.

    A class rather than a generator so that an exception leaving the block is
    observed in ``__exit__`` and never caught: the span records it and it
    keeps propagating untouched.

    Args:
        name: The span name.
        kind: The OpenInference span kind value.
        attributes: Attributes to set at start.
        scope: Name to register the span under for :func:`annotate`.
        root: The tracer, mode and size cap when this span opens a new trace;
            ``None`` for a child of the active frame.
    """

    def __init__(
        self,
        name: str,
        *,
        kind: str,
        attributes: Attributes | None,
        scope: str | None,
        root: tuple[Tracer, TraceMode, int] | None = None,
    ) -> None:
        self._name = name
        self._kind = kind
        self._attributes = attributes
        self._scope = scope
        self._root = root
        self._span: Span | None = None
        self._token: Token[_Frame | None] | None = None

    def __enter__(self) -> Span | None:
        """Start the span and make it current, or do nothing when untraced."""
        if self._root is not None:
            tracer, mode, limit = self._root
            sp = tracer.start_span(self._name)
            frame = _Frame(
                tracer=tracer,
                mode=mode,
                max_attribute_chars=limit,
                current=sp,
                labels={},
                scopes={},
            )
        else:
            active = _FRAME.get()
            if active is None:
                return None
            frame = active
            sp = frame.tracer.start_span(self._name, context=set_span_in_context(frame.current))
        sp.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, self._kind)
        for key, value in frame.labels.items():
            sp.set_attribute(key, value)
        if self._attributes:
            _apply(sp, self._attributes, frame.max_attribute_chars)
        scopes = frame.scopes if self._scope is None else {**frame.scopes, self._scope: sp}
        self._span = sp
        self._token = _FRAME.set(replace(frame, current=sp, scopes=scopes))
        return sp

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Record how the block ended, end the span, restore the previous frame."""
        sp = self._span
        if sp is None or self._token is None:
            return
        if isinstance(exc, asyncio.CancelledError):
            # Cancellation is how a disconnect or a shutdown stops work, not a
            # failure of the work itself.
            sp.set_attribute(CANCELLED, True)
        elif isinstance(exc, Exception):
            sp.record_exception(exc)
            sp.set_status(StatusCode.ERROR, f"{type(exc).__name__}: {exc}")
        elif exc is None and _ended_normally_unmarked(sp):
            # Only a normal exit earns OK. The SDK ignores later status changes
            # once OK is set, so this is decided last, at the end of the block.
            sp.set_status(StatusCode.OK)
        sp.end()
        _FRAME.reset(self._token)


def request_trace(
    tracer: Tracer, *, mode: TraceMode, max_attribute_chars: int, name: str
) -> _SpanScope:
    """Activate tracing for one request and open its root span.

    The root span is the current span for the block and is registered under
    the scope ``"request"``. On exit the span ends (with the same status rule
    as :func:`span`, except that a root marked ``golem.client_disconnected``
    is left unset) and the previous (untraced) state is restored; work still
    running in tasks created inside the block keeps its own copy of the
    context, so its spans join the same trace.

    Args:
        tracer: The tracer of the project this trace belongs to.
        mode: Which project that is.
        max_attribute_chars: The per-attribute size cap for the whole trace.
        name: The root span's initial name.

    Returns:
        A context manager yielding the root span.
    """
    return _SpanScope(
        name,
        kind=AGENT,
        attributes=None,
        scope=REQUEST_SCOPE,
        root=(tracer, mode, max_attribute_chars),
    )


def is_active() -> bool:
    """Return whether the current request is being traced."""
    return _FRAME.get() is not None


def current_trace_id() -> str | None:
    """Return the active trace id as 32 lowercase hex characters, or ``None``."""
    frame = _FRAME.get()
    if frame is None:
        return None
    return format_trace_id(frame.current.get_span_context().trace_id)


def current_mode() -> TraceMode | None:
    """Return the active trace's mode, or ``None`` when untraced."""
    frame = _FRAME.get()
    return None if frame is None else frame.mode


def span(
    name: str,
    *,
    kind: str,
    attributes: Attributes | None = None,
    scope: str | None = None,
) -> _SpanScope:
    """Run a child span of the current span for the duration of a block.

    The span carries the OpenInference span kind and every active label. An
    exception leaving the block is recorded with error status and re-raised;
    a cancellation sets ``golem.cancelled`` and leaves the status unset. A
    block that exits normally ends the span with OK status, unless its status
    was already set inside the block.

    Args:
        name: The span name.
        kind: The OpenInference span kind value (:data:`AGENT`, :data:`CHAIN`,
            :data:`LLM`, :data:`TOOL`).
        attributes: Attributes to set at start; ``None`` values are skipped.
        scope: Name to register the span under, so descendants can reach it
            with :func:`annotate`.

    Returns:
        A context manager yielding the span, or ``None`` when untraced.
    """
    return _SpanScope(name, kind=kind, attributes=attributes, scope=scope)


@contextmanager
def labels(
    *,
    round_number: int | None = None,
    subtask_id: str | None = None,
    subtask_label: str | None = None,
    phase: str | None = None,
) -> Iterator[None]:
    """Add labels that every span opened beneath this block will carry.

    Each label is emitted under a fixed attribute key. Labels flow downward
    only, and a label must be active when the task that opens the span is
    created. A ``None`` argument leaves that label as it was.

    Args:
        round_number: The research round, emitted as ``golem.round.number``.
        subtask_id: The subtask's id, emitted as ``golem.subtask.id``.
        subtask_label: The subtask's short title, emitted as
            ``golem.subtask.label``.
        phase: What the LLM call beneath serves, emitted as ``golem.phase``.

    Yields:
        Nothing.
    """
    frame = _FRAME.get()
    if frame is None:
        yield
        return
    given: dict[str, LabelValue | None] = {
        ROUND_NUMBER: round_number,
        SUBTASK_ID: subtask_id,
        SUBTASK_LABEL: subtask_label,
        PHASE: phase,
    }
    added = {key: value for key, value in given.items() if value is not None}
    token = _FRAME.set(replace(frame, labels={**frame.labels, **added}))
    try:
        yield
    finally:
        _FRAME.reset(token)


def set_attributes(attributes: Attributes) -> None:
    """Set attributes on the current span. No-op when untraced.

    Args:
        attributes: The attributes; ``None`` values are skipped.
    """
    frame = _FRAME.get()
    if frame is None:
        return
    _apply(frame.current, attributes, frame.max_attribute_chars)


def add_event(name: str, attributes: Attributes | None = None) -> None:
    """Add an event to the current span. No-op when untraced.

    Args:
        name: The event name.
        attributes: The event attributes; ``None`` values are skipped.
    """
    frame = _FRAME.get()
    if frame is None:
        return
    frame.current.add_event(name, _capped(attributes, frame.max_attribute_chars))


def record_exception(exc: Exception, *, scope: str | None = None) -> None:
    """Record a handled exception on a span, with error status.

    For an exception that is caught and so never leaves a span block.

    Args:
        exc: The exception that was handled.
        scope: Record on the span registered under this scope; ``None`` for
            the current span. An unknown scope is a no-op.
    """
    frame = _FRAME.get()
    if frame is None:
        return
    target = frame.current if scope is None else frame.scopes.get(scope)
    if target is None:
        return
    target.record_exception(exc)
    target.set_status(StatusCode.ERROR, f"{type(exc).__name__}: {exc}")


def mark_error(description: str, *, scope: str | None = None) -> None:
    """Set error status on a span without recording an exception.

    For a failure that is not an exception at this point, such as an HTTP
    error response. No-op when untraced or when the scope is unknown.

    Args:
        description: The status description.
        scope: Mark the span registered under this scope; ``None`` for the
            current span.
    """
    frame = _FRAME.get()
    if frame is None:
        return
    target = frame.current if scope is None else frame.scopes.get(scope)
    if target is None:
        return
    target.set_status(StatusCode.ERROR, description)


def annotate(scope: str, attributes: Attributes) -> None:
    """Set attributes on the span an ancestor registered under ``scope``.

    The only upward channel. An unknown scope is a no-op, as is an untraced
    request.

    Args:
        scope: The scope name the target span was registered under.
        attributes: The attributes; ``None`` values are skipped.
    """
    frame = _FRAME.get()
    if frame is None:
        return
    target = frame.scopes.get(scope)
    if target is None:
        return
    _apply(target, attributes, frame.max_attribute_chars)


def rename(scope: str, name: str) -> None:
    """Rename the span registered under ``scope``. No-op when untraced or unknown.

    Args:
        scope: The scope name the target span was registered under.
        name: The new span name.
    """
    frame = _FRAME.get()
    if frame is None:
        return
    target = frame.scopes.get(scope)
    if target is not None:
        target.update_name(name)


def rename_current(name: str) -> None:
    """Rename the current span. No-op when untraced.

    For a span whose final name is only known inside its block, such as a tool
    span whose tool turns out not to exist.

    Args:
        name: The new span name.
    """
    frame = _FRAME.get()
    if frame is None:
        return
    frame.current.update_name(name)


def tool_span(name: str, *, call_id: str | None, raw_args: Mapping[str, Any]) -> _SpanScope:
    """Run a TOOL span around one tool call.

    The arguments are serialized only when the request is traced.

    Args:
        name: The tool name; the span is named ``tool.<name>``.
        call_id: The model's tool call id, when it sent one.
        raw_args: The raw, unvalidated arguments from the model.

    Returns:
        A context manager yielding the span, or ``None`` when untraced.
    """
    if _FRAME.get() is None:
        return _SpanScope(name, kind=TOOL, attributes=None, scope=None)
    return _SpanScope(
        f"tool.{name}",
        kind=TOOL,
        attributes={
            SpanAttributes.TOOL_NAME: name,
            SpanAttributes.TOOL_ID: call_id,
            SpanAttributes.INPUT_VALUE: json.dumps(raw_args, ensure_ascii=False, default=str),
            SpanAttributes.INPUT_MIME_TYPE: OpenInferenceMimeTypeValues.JSON.value,
        },
        scope=None,
    )


def record_tool_result(
    sp: Span | None,
    *,
    output: str,
    success: bool,
    error: str | None,
    sources_json: str | None,
) -> None:
    """Record a tool call's outcome on its span. No-op when ``sp`` is ``None``.

    A result that reports failure also ends the span with ERROR status,
    described by the first characters of the tool's error text. A successful
    result leaves the status alone, so the span ends OK.

    Args:
        sp: The span :func:`tool_span` yielded.
        output: The content string the model will receive.
        success: Whether the tool reported success.
        error: The tool's error message, if any.
        sources_json: JSON list of the citable sources the call produced, or
            ``None`` when it produced none.
    """
    frame = _FRAME.get()
    if sp is None or frame is None:
        return
    _apply(
        sp,
        {
            SpanAttributes.OUTPUT_VALUE: output,
            "golem.tool.success": success,
            "golem.tool.error": error,
            "golem.tool.sources": sources_json,
        },
        frame.max_attribute_chars,
    )
    if not success:
        # A tool that reports failure is a failed span, so failed fetches and
        # searches stand out in a trace. Nothing was raised, so there is no
        # exception event, and only this span is marked: the run goes on.
        sp.set_status(StatusCode.ERROR, (error or _TOOL_FAILED)[:_TOOL_ERROR_DESCRIPTION_CHARS])
