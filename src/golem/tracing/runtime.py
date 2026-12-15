"""The process-wide tracing runtime: providers, exporters, switch and health.

One :class:`TracingRuntime` is built at startup and stored on ``app.state``.
It owns two OpenTelemetry tracer providers, one per trace project (ad hoc and
eval), the mutable on/off switch, and what is known about export health. No
global tracer provider is registered: a request picks its tracer through
:meth:`TracingRuntime.tracer_for`.
"""

import logging
import os
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

import httpx
from openinference.semconv.resource import ResourceAttributes
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import SERVICE_NAME, SERVICE_VERSION, Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.trace import Tracer

from golem.config import TracingConfig

logger = logging.getLogger(__name__)

_SERVICE_NAME = "golem"
_TRACER_NAME = "golem"
# The SDK default of 128 attributes per span would silently drop message
# attributes on a long transcript (several attributes per message).
_MAX_SPAN_ATTRIBUTES = 10_000
# Headroom over Golem's own cap, so the SDK's silent cut never fires on a value
# Golem already truncated with its visible marker.
_SDK_LENGTH_HEADROOM = 1024
_ENDPOINT_CHECK_TIMEOUT_SECONDS = 5.0


class TraceMode(StrEnum):
    """Which trace project a traced request belongs to.

    Attributes:
        AD_HOC: Traced because the runtime switch was on.
        EVAL: Traced because the request forced it with the trace header.
    """

    AD_HOC = "adhoc"
    EVAL = "eval"


class TracingUnavailableError(RuntimeError):
    """Raised when a tracer or the switch is requested but no endpoint is configured."""


@dataclass(frozen=True)
class ExportStatus:
    """What is known about one project's span export.

    Args:
        last_result: Outcome of the latest export batch, or ``"never"``.
        last_export_at: When the latest batch finished (UTC).
        last_success_at: When the latest successful batch finished (UTC).
        spans_exported: Spans in successful batches.
        batches_failed: Batches the exporter reported as failed.
        attr_chars_exported: Summed length of the string attribute values in
            successfully exported spans.
    """

    last_result: Literal["never", "ok", "failed"]
    last_export_at: datetime | None
    last_success_at: datetime | None
    spans_exported: int
    batches_failed: int
    attr_chars_exported: int


@dataclass(frozen=True)
class EndpointCheck:
    """Result of the one-shot reachability check of the trace endpoint.

    Args:
        outcome: ``"unchecked"`` until a check has run.
        status_code: The HTTP status, when the endpoint answered.
        checked_at: When the check finished (UTC).
    """

    outcome: Literal["unchecked", "ok", "auth", "error", "unreachable", "timeout"]
    status_code: int | None
    checked_at: datetime | None


_NEVER_EXPORTED = ExportStatus(
    last_result="never",
    last_export_at=None,
    last_success_at=None,
    spans_exported=0,
    batches_failed=0,
    attr_chars_exported=0,
)
_UNCHECKED = EndpointCheck(outcome="unchecked", status_code=None, checked_at=None)


def _attribute_chars(spans: Sequence[ReadableSpan]) -> int:
    """Sum the lengths of the string attribute values across spans.

    Args:
        spans: The spans of one export batch.

    Returns:
        Total characters in string values and in the string items of
        list-valued attributes.
    """
    total = 0
    for span in spans:
        for value in (span.attributes or {}).values():
            if isinstance(value, str):
                total += len(value)
            elif isinstance(value, Sequence) and not isinstance(value, bytes):
                total += sum(len(item) for item in value if isinstance(item, str))
    return total


class ObservedExporter(SpanExporter):
    """A span exporter that delegates and records every outcome.

    The batch worker thread calls :meth:`export`; the event loop reads
    :meth:`status`, so the counters sit behind a lock.

    A failure result is counted and returned. An exception from the wrapped
    exporter is counted as a failed batch and then propagates to the SDK's
    batch worker, which already contains and logs it; catching it here would
    need a broad ``except``.

    Args:
        inner: The exporter that actually sends the spans.
    """

    def __init__(self, inner: SpanExporter) -> None:
        self._inner = inner
        self._lock = threading.Lock()
        self._status = _NEVER_EXPORTED

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        """Export a batch through the wrapped exporter and record the result.

        Args:
            spans: The batch to export.

        Returns:
            The wrapped exporter's result.
        """
        # Start from FAILURE so an exception leaving the wrapped exporter is
        # still recorded by the finally.
        result = SpanExportResult.FAILURE
        try:
            result = self._inner.export(spans)
        finally:
            self._record(spans, succeeded=result is SpanExportResult.SUCCESS)
        return result

    def _record(self, spans: Sequence[ReadableSpan], *, succeeded: bool) -> None:
        """Fold one batch outcome into the status.

        Args:
            spans: The batch that was exported.
            succeeded: Whether the wrapped exporter reported success.
        """
        now = datetime.now(UTC)
        chars = _attribute_chars(spans) if succeeded else 0
        with self._lock:
            previous = self._status
            if succeeded:
                self._status = ExportStatus(
                    last_result="ok",
                    last_export_at=now,
                    last_success_at=now,
                    spans_exported=previous.spans_exported + len(spans),
                    batches_failed=previous.batches_failed,
                    attr_chars_exported=previous.attr_chars_exported + chars,
                )
            else:
                self._status = ExportStatus(
                    last_result="failed",
                    last_export_at=now,
                    last_success_at=previous.last_success_at,
                    spans_exported=previous.spans_exported,
                    batches_failed=previous.batches_failed + 1,
                    attr_chars_exported=previous.attr_chars_exported,
                )

    def status(self) -> ExportStatus:
        """Return the current export status snapshot."""
        with self._lock:
            return self._status

    def shutdown(self) -> None:
        """Shut the wrapped exporter down."""
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        """Flush the wrapped exporter.

        Args:
            timeout_millis: Time budget passed through to the wrapped exporter.

        Returns:
            The wrapped exporter's result.
        """
        return self._inner.force_flush(timeout_millis)


class TracingRuntime:
    """Process-lifetime tracing state: providers, the switch, export health.

    Built by :func:`build_tracing`; not constructed directly.

    Args:
        config: The tracing configuration.
        auth_headers: Headers carrying the bearer token, or empty.
        providers: One tracer provider per mode; empty when unavailable.
        exporters: The observed exporter of each provider.

    Attributes:
        available: Whether an endpoint is configured.
        default_enabled: The golem.yaml value of the switch.
        enabled: The switch; starts at ``default_enabled``.
        changed_at: When the switch was last flipped at runtime (UTC), or
            ``None`` while it still holds the golem.yaml value.
        api_key_present: Whether a bearer token was found in the environment.
        api_key_env: Name of the environment variable the token is read from.
        endpoint: The configured OTLP traces URL, or ``None``.
        project: The ad hoc project name.
        eval_project: The eval project name.
        max_attribute_chars: The per-attribute size cap.
    """

    def __init__(
        self,
        config: TracingConfig,
        *,
        auth_headers: dict[str, str],
        providers: dict[TraceMode, TracerProvider],
        exporters: dict[TraceMode, ObservedExporter],
    ) -> None:
        self.available: bool = config.endpoint is not None
        self.default_enabled: bool = config.enabled and self.available
        self.enabled: bool = self.default_enabled
        self.changed_at: datetime | None = None
        self.api_key_present: bool = bool(auth_headers)
        self.api_key_env: str = config.api_key_env
        self.endpoint: str | None = config.endpoint
        self.project: str = config.project
        self.eval_project: str = config.eval_project
        self.max_attribute_chars: int = config.max_attribute_chars
        # Holds the bearer token. Deliberately has no accessor and is never
        # logged or rendered.
        self._auth_headers = auth_headers
        self._providers = providers
        self._exporters = exporters
        self._endpoint_check = _UNCHECKED
        self._shut_down = False

    def set_enabled(self, value: bool) -> None:
        """Flip the runtime switch. A restart returns it to the golem.yaml value.

        Args:
            value: The new switch state.

        Raises:
            TracingUnavailableError: If no endpoint is configured.
        """
        if not self.available:
            raise TracingUnavailableError(
                "tracing is not configured: set observability.tracing.endpoint"
            )
        self.enabled = value
        self.changed_at = datetime.now(UTC)

    def tracer_for(self, mode: TraceMode) -> Tracer:
        """Return the tracer whose spans go to the mode's project.

        Args:
            mode: Which project the trace belongs to.

        Returns:
            A tracer bound to that project's provider.

        Raises:
            TracingUnavailableError: If no endpoint is configured.
        """
        provider = self._providers.get(mode)
        if provider is None:
            raise TracingUnavailableError(
                "tracing is not configured: set observability.tracing.endpoint"
            )
        return provider.get_tracer(_TRACER_NAME)

    def export_status(self, mode: TraceMode) -> ExportStatus:
        """Return what is known about one project's export.

        Args:
            mode: Which project.

        Returns:
            The export status; ``"never"`` when unavailable or nothing was
            exported yet.
        """
        exporter = self._exporters.get(mode)
        return _NEVER_EXPORTED if exporter is None else exporter.status()

    def endpoint_check(self) -> EndpointCheck:
        """Return the stored result of the latest endpoint check."""
        return self._endpoint_check

    async def check_endpoint(self) -> EndpointCheck:
        """Probe the trace endpoint once with an empty POST and store the result.

        Never raises: every transport failure maps to an outcome. Does nothing
        when no endpoint is configured.

        Returns:
            The check result.
        """
        if self.endpoint is None:
            return self._endpoint_check
        headers = {"Content-Type": "application/x-protobuf", **self._auth_headers}
        outcome: Literal["ok", "auth", "error", "unreachable", "timeout"]
        status_code: int | None = None
        try:
            async with httpx.AsyncClient(timeout=_ENDPOINT_CHECK_TIMEOUT_SECONDS) as client:
                response = await client.post(self.endpoint, content=b"", headers=headers)
        except httpx.TimeoutException:
            outcome = "timeout"
        except (httpx.HTTPError, httpx.InvalidURL):
            # HTTPError is httpx's base for every transport and protocol
            # failure; InvalidURL sits outside it.
            outcome = "unreachable"
        else:
            status_code = response.status_code
            if response.is_success:
                outcome = "ok"
            elif status_code in (401, 403):
                outcome = "auth"
            else:
                outcome = "error"
        self._endpoint_check = EndpointCheck(
            outcome=outcome, status_code=status_code, checked_at=datetime.now(UTC)
        )
        logger.info(
            "tracing endpoint check",
            extra={"outcome": outcome, "status_code": status_code, "endpoint": self.endpoint},
        )
        return self._endpoint_check

    def flush(self) -> None:
        """Export every queued span now, blocking until the exporters return.

        Meant for tests. The SDK's flush ignores its timeout, so this blocks
        for as long as an export takes; production code relies on the
        background batch worker and on :meth:`shutdown` instead.
        """
        for provider in self._providers.values():
            provider.force_flush()

    def shutdown(self, timeout_seconds: float = 5.0) -> None:
        """Flush what is queued and shut both providers down, within a time bound.

        Each provider's shutdown makes its batch worker export the remaining
        queue and exit. The SDK waits up to 30 seconds per provider for that
        and offers no shorter bound, so each shutdown runs in a helper thread
        that this method stops waiting for at the deadline. A helper still
        blocked on an unreachable endpoint is a daemon thread and dies with
        the process.

        Args:
            timeout_seconds: The most this call may block.
        """
        if self._shut_down:
            return
        self._shut_down = True
        deadline = time.monotonic() + timeout_seconds
        helpers = [
            threading.Thread(
                target=provider.shutdown, name=f"golem-tracing-shutdown-{mode}", daemon=True
            )
            for mode, provider in self._providers.items()
        ]
        for helper in helpers:
            helper.start()
        for helper in helpers:
            helper.join(max(0.0, deadline - time.monotonic()))
        unfinished = [helper.name for helper in helpers if helper.is_alive()]
        if unfinished:
            logger.warning(
                "tracing shutdown timed out; queued spans may be lost",
                extra={"timeout_seconds": timeout_seconds, "unfinished": unfinished},
            )


def _read_auth_headers(api_key_env: str) -> dict[str, str]:
    """Read the bearer token from the environment, once.

    Args:
        api_key_env: Name of the environment variable holding the token.

    Returns:
        The ``Authorization`` header, or an empty dict when the variable is
        unset or blank.
    """
    token = os.environ.get(api_key_env, "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


def build_tracing(
    config: TracingConfig,
    *,
    service_version: str,
    exporter_factory: Callable[[TraceMode], SpanExporter] | None = None,
) -> TracingRuntime:
    """Build the tracing runtime from configuration.

    With no endpoint the runtime is unavailable: no provider, exporter or
    thread is created. With one, both providers are built even when tracing is
    disabled, so the status page switch and the force header work without a
    restart.

    Args:
        config: The tracing configuration.
        service_version: The Golem version, recorded on every span's resource.
        exporter_factory: Builds the exporter for a mode in place of the OTLP
            exporter. For tests, which pass an in-memory exporter.

    Returns:
        The runtime.
    """
    auth_headers = _read_auth_headers(config.api_key_env)
    if config.endpoint is None:
        return TracingRuntime(config, auth_headers={}, providers={}, exporters={})

    endpoint = config.endpoint
    project_names = {TraceMode.AD_HOC: config.project, TraceMode.EVAL: config.eval_project}
    providers: dict[TraceMode, TracerProvider] = {}
    exporters: dict[TraceMode, ObservedExporter] = {}
    for mode, project_name in project_names.items():
        inner = (
            exporter_factory(mode)
            if exporter_factory is not None
            else OTLPSpanExporter(
                endpoint=endpoint,
                headers=auth_headers,
                timeout=config.export.timeout_seconds,
            )
        )
        observed = ObservedExporter(inner)
        provider = TracerProvider(
            # Explicit, so an OTEL_TRACES_SAMPLER left in the environment
            # cannot make a run half-captured.
            sampler=ALWAYS_ON,
            resource=Resource.create(
                {
                    SERVICE_NAME: _SERVICE_NAME,
                    SERVICE_VERSION: service_version,
                    ResourceAttributes.PROJECT_NAME: project_name,
                }
            ),
            # Golem shuts the providers down itself, with a time bound; the
            # SDK's own atexit hook would wait up to 30 seconds per provider.
            shutdown_on_exit=False,
            span_limits=SpanLimits(
                max_attributes=_MAX_SPAN_ATTRIBUTES,
                max_span_attributes=_MAX_SPAN_ATTRIBUTES,
                max_span_attribute_length=config.max_attribute_chars + _SDK_LENGTH_HEADROOM,
            ),
        )
        provider.add_span_processor(
            BatchSpanProcessor(
                observed,
                max_queue_size=config.export.max_queue_size,
                schedule_delay_millis=config.export.schedule_delay_ms,
                max_export_batch_size=config.export.max_batch_size,
            )
        )
        providers[mode] = provider
        exporters[mode] = observed
    logger.info(
        "tracing runtime built",
        extra={
            "endpoint": endpoint,
            "enabled": config.enabled,
            "project": config.project,
            "eval_project": config.eval_project,
            "api_key_present": bool(auth_headers),
        },
    )
    return TracingRuntime(
        config, auth_headers=auth_headers, providers=providers, exporters=exporters
    )
