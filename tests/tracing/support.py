"""Shared helpers for tracing tests: an in-memory runtime and span lookups."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from golem import tracing
from golem.config import TracingConfig
from golem.tracing import TraceMode, TracingRuntime, build_tracing

ENDPOINT = "http://phoenix.test:6006/v1/traces"


class MemoryTracing:
    """A tracing runtime whose two projects export to in-memory exporters.

    Args:
        enabled: The startup value of the runtime switch.
        max_attribute_chars: The per-attribute size cap.
    """

    def __init__(self, *, enabled: bool = False, max_attribute_chars: int = 262_144) -> None:
        self.exporters: dict[TraceMode, InMemorySpanExporter] = {
            TraceMode.AD_HOC: InMemorySpanExporter(),
            TraceMode.EVAL: InMemorySpanExporter(),
        }
        self.runtime: TracingRuntime = build_tracing(
            TracingConfig(
                enabled=enabled, endpoint=ENDPOINT, max_attribute_chars=max_attribute_chars
            ),
            service_version="0.0.0-test",
            exporter_factory=lambda mode: self.exporters[mode],
        )

    def spans(self, mode: TraceMode = TraceMode.AD_HOC) -> list[ReadableSpan]:
        """Flush and return the finished spans of one project, in end order."""
        self.runtime.flush()
        return list(self.exporters[mode].get_finished_spans())

    def by_name(self, name: str, mode: TraceMode = TraceMode.AD_HOC) -> list[ReadableSpan]:
        """Return the finished spans with the given name."""
        return [s for s in self.spans(mode) if s.name == name]

    def one(self, name: str, mode: TraceMode = TraceMode.AD_HOC) -> ReadableSpan:
        """Return the single finished span with the given name."""
        matches = self.by_name(name, mode)
        assert len(matches) == 1, f"expected one {name!r} span, got {[s.name for s in matches]}"
        return matches[0]

    @contextmanager
    def request(
        self, mode: TraceMode = TraceMode.AD_HOC, name: str = "golem.request"
    ) -> Iterator[None]:
        """Open a root request trace, as the middleware does."""
        with tracing.request_trace(
            self.runtime.tracer_for(mode),
            mode=mode,
            max_attribute_chars=self.runtime.max_attribute_chars,
            name=name,
        ):
            yield

    def close(self) -> None:
        """Shut the runtime down."""
        self.runtime.shutdown(timeout_seconds=2.0)


def attrs(span: ReadableSpan) -> Mapping[str, Any]:
    """Return a span's attributes (never ``None``)."""
    return span.attributes or {}


def parent_name(span: ReadableSpan, spans: list[ReadableSpan]) -> str | None:
    """Return the name of a span's parent among ``spans``, or ``None`` for a root."""
    if span.parent is None:
        return None
    for candidate in spans:
        if candidate.context is not None and candidate.context.span_id == span.parent.span_id:
            return candidate.name
    return "<missing>"


def events(span: ReadableSpan, name: str) -> list[Mapping[str, Any]]:
    """Return the attribute maps of a span's events with the given name."""
    return [dict(e.attributes or {}) for e in span.events if e.name == name]
