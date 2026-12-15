"""OpenTelemetry tracing for Golem, with OpenInference conventions.

A leaf package: it imports :mod:`golem.config` types and third-party packages
only, never the API, agent, LLM, tool or health layers.

Typical use at a span seam::

    from golem import tracing

    with tracing.span("research.decompose", kind=tracing.CHAIN) as sp:
        ...
        if sp is not None:
            tracing.set_attributes({"golem.decision": "plan"})

Two conventions for new code:

- Wrap every new graph node in ``tracing.span`` inside its builder closure.
- Any call to ``registry.invoke`` outside ``execute_tools`` must be wrapped in
  ``tracing.tool_span``.
"""

from openinference.semconv.trace import OpenInferenceMimeTypeValues, SpanAttributes

from golem.tracing import attributes
from golem.tracing.attributes import AttributeValue
from golem.tracing.context import (
    AGENT,
    CHAIN,
    CLIENT_DISCONNECTED,
    LLM,
    REQUEST_SCOPE,
    TOOL,
    add_event,
    annotate,
    current_mode,
    current_trace_id,
    is_active,
    labels,
    mark_error,
    record_exception,
    record_tool_result,
    rename,
    rename_current,
    request_trace,
    set_attributes,
    span,
    tool_span,
)
from golem.tracing.runtime import (
    EndpointCheck,
    ExportStatus,
    ObservedExporter,
    TraceMode,
    TracingRuntime,
    TracingUnavailableError,
    build_tracing,
)

JSON_MIME_TYPE: str = OpenInferenceMimeTypeValues.JSON.value

__all__ = [
    "AGENT",
    "CHAIN",
    "CLIENT_DISCONNECTED",
    "JSON_MIME_TYPE",
    "LLM",
    "REQUEST_SCOPE",
    "TOOL",
    "AttributeValue",
    "EndpointCheck",
    "ExportStatus",
    "ObservedExporter",
    "SpanAttributes",
    "TraceMode",
    "TracingRuntime",
    "TracingUnavailableError",
    "add_event",
    "annotate",
    "attributes",
    "build_tracing",
    "current_mode",
    "current_trace_id",
    "is_active",
    "labels",
    "mark_error",
    "record_exception",
    "record_tool_result",
    "rename",
    "rename_current",
    "request_trace",
    "set_attributes",
    "span",
    "tool_span",
]
