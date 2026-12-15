"""Unit tests for golem.tracing.runtime: providers, export health, endpoint check."""

import logging
import threading
import time
from collections.abc import Sequence
from typing import Any

import httpx
import pytest
import respx
from openinference.semconv.resource import ResourceAttributes
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from golem import tracing
from golem.config import TracingConfig, TracingExportConfig
from golem.tracing import (
    ObservedExporter,
    TraceMode,
    TracingUnavailableError,
    build_tracing,
)
from golem.tracing import runtime as runtime_module
from tests.tracing.support import ENDPOINT, MemoryTracing

SECRET = "s3cr3t-token-value"
_WORKER_THREAD = "OtelBatchSpanRecordProcessor"


def _batch_threads() -> int:
    return sum(1 for t in threading.enumerate() if t.name == _WORKER_THREAD)


class _ScriptedExporter(SpanExporter):
    """An exporter that returns scripted results, or raises."""

    def __init__(self, results: list[SpanExportResult | Exception]) -> None:
        self._results = results
        self.shutdown_called = False

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        result = self._results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def shutdown(self) -> None:
        self.shutdown_called = True


class _RaisesFirstExporter(SpanExporter):
    """An exporter that raises on its first ``raising_calls`` exports, then succeeds.

    Args:
        raising_calls: How many leading ``export`` calls raise.
    """

    def __init__(self, raising_calls: int = 1) -> None:
        self._raising_calls = raising_calls
        self.calls = 0
        self.exported: list[str] = []

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.calls += 1
        if self.calls <= self._raising_calls:
            raise RuntimeError("exporter blew up")
        self.exported.extend(s.name for s in spans)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


class TestUnavailable:
    """No endpoint means no provider, no exporter, no thread."""

    def test_unavailable_runtime(self) -> None:
        before = _batch_threads()
        runtime = build_tracing(TracingConfig(), service_version="1.2.3")
        assert runtime.available is False
        assert runtime.enabled is False
        assert runtime.default_enabled is False
        assert _batch_threads() == before
        with pytest.raises(TracingUnavailableError):
            runtime.tracer_for(TraceMode.AD_HOC)
        with pytest.raises(TracingUnavailableError):
            runtime.set_enabled(True)
        assert runtime.export_status(TraceMode.AD_HOC).last_result == "never"
        assert runtime.endpoint_check().outcome == "unchecked"
        runtime.flush()
        runtime.shutdown()

    async def test_check_endpoint_is_a_no_op(self) -> None:
        runtime = build_tracing(TracingConfig(), service_version="1.2.3")
        assert (await runtime.check_endpoint()).outcome == "unchecked"


class TestProviders:
    """Two providers, one per project, built even when tracing is off."""

    def test_two_projects_and_service_identity(self) -> None:
        mem = MemoryTracing()
        try:
            assert mem.runtime.available is True
            assert mem.runtime.enabled is False
            with mem.request(TraceMode.AD_HOC):
                pass
            with mem.request(TraceMode.EVAL):
                pass
            adhoc = mem.spans(TraceMode.AD_HOC)[0].resource.attributes
            evals = mem.spans(TraceMode.EVAL)[0].resource.attributes
            assert adhoc[ResourceAttributes.PROJECT_NAME] == "golem"
            assert evals[ResourceAttributes.PROJECT_NAME] == "golem-evals"
            for resource in (adhoc, evals):
                assert resource["service.name"] == "golem"
                assert resource["service.version"] == "0.0.0-test"
        finally:
            mem.close()

    def test_switch_state(self) -> None:
        mem = MemoryTracing(enabled=True)
        try:
            runtime = mem.runtime
            assert runtime.default_enabled is True
            assert runtime.enabled is True
            assert runtime.changed_at is None
            runtime.set_enabled(False)
            assert runtime.enabled is False
            assert runtime.default_enabled is True
            assert runtime.changed_at is not None
        finally:
            mem.close()

    def test_batch_settings_come_from_config(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[dict[str, Any]] = []
        real = runtime_module.BatchSpanProcessor

        def spy(exporter: SpanExporter, **kwargs: Any) -> Any:  # noqa: ANN401
            seen.append(kwargs)
            return real(exporter, **kwargs)

        monkeypatch.setattr(runtime_module, "BatchSpanProcessor", spy)
        runtime = build_tracing(
            TracingConfig(
                endpoint=ENDPOINT,
                export=TracingExportConfig(
                    max_queue_size=32, max_batch_size=4, schedule_delay_ms=500
                ),
            ),
            service_version="1",
            exporter_factory=lambda mode: InMemorySpanExporter(),
        )
        runtime.shutdown(timeout_seconds=2.0)
        assert len(seen) == 2
        for kwargs in seen:
            assert kwargs["max_queue_size"] == 32
            assert kwargs["max_export_batch_size"] == 4
            assert kwargs["schedule_delay_millis"] == 500


class TestApiKey:
    """The bearer token is read once from the named env var and never shown."""

    def _capture_default_exporters(self, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
        created: list[dict[str, Any]] = []

        def fake(**kwargs: Any) -> SpanExporter:  # noqa: ANN401
            created.append(kwargs)
            return InMemorySpanExporter()

        monkeypatch.setattr(runtime_module, "OTLPSpanExporter", fake)
        return created

    def test_header_sent_when_env_var_is_set(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        created = self._capture_default_exporters(monkeypatch)
        monkeypatch.setenv("MY_PHOENIX_KEY", SECRET)
        with caplog.at_level(logging.DEBUG):
            runtime = build_tracing(
                TracingConfig(
                    endpoint=ENDPOINT,
                    api_key_env="MY_PHOENIX_KEY",
                    export=TracingExportConfig(timeout_seconds=3.0),
                ),
                service_version="1",
            )
        try:
            assert runtime.api_key_present is True
            assert len(created) == 2
            for kwargs in created:
                assert kwargs["endpoint"] == ENDPOINT
                assert kwargs["headers"] == {"Authorization": f"Bearer {SECRET}"}
                assert kwargs["timeout"] == 3.0
            assert SECRET not in repr(runtime)
            assert SECRET not in str(runtime)
            assert SECRET not in caplog.text
        finally:
            runtime.shutdown(timeout_seconds=2.0)

    @pytest.mark.parametrize("value", [None, "", "   "])
    def test_no_header_when_env_var_is_unset_or_blank(
        self, monkeypatch: pytest.MonkeyPatch, value: str | None
    ) -> None:
        created = self._capture_default_exporters(monkeypatch)
        if value is None:
            monkeypatch.delenv("PHOENIX_API_KEY", raising=False)
        else:
            monkeypatch.setenv("PHOENIX_API_KEY", value)
        runtime = build_tracing(TracingConfig(endpoint=ENDPOINT), service_version="1")
        try:
            assert runtime.api_key_present is False
            assert all(kwargs["headers"] == {} for kwargs in created)
        finally:
            runtime.shutdown(timeout_seconds=2.0)


class TestObservedExporter:
    """ObservedExporter records every export outcome."""

    def _span(self, mem: MemoryTracing, value: str) -> ReadableSpan:
        with mem.request(), tracing.span("s", kind=tracing.CHAIN, attributes={"v": value}):
            pass
        return mem.one("s")

    def test_counts_successes_and_failures(self) -> None:
        mem = MemoryTracing()
        try:
            span = self._span(mem, "abcde")
        finally:
            mem.close()
        observed = ObservedExporter(
            _ScriptedExporter(
                [SpanExportResult.SUCCESS, SpanExportResult.FAILURE, SpanExportResult.SUCCESS]
            )
        )
        assert observed.status().last_result == "never"
        assert observed.status().last_export_at is None

        assert observed.export([span, span]) is SpanExportResult.SUCCESS
        first = observed.status()
        assert first.last_result == "ok"
        assert first.spans_exported == 2
        assert first.batches_failed == 0
        assert first.last_success_at is not None
        # "abcde" plus the span kind value "CHAIN", twice.
        assert first.attr_chars_exported == 2 * (len("abcde") + len("CHAIN"))

        assert observed.export([span]) is SpanExportResult.FAILURE
        second = observed.status()
        assert second.last_result == "failed"
        assert second.spans_exported == 2
        assert second.batches_failed == 1
        assert second.last_success_at == first.last_success_at
        assert second.attr_chars_exported == first.attr_chars_exported

        assert observed.export([span]) is SpanExportResult.SUCCESS
        third = observed.status()
        assert third.last_result == "ok"
        assert third.spans_exported == 3
        assert third.batches_failed == 1

    def test_a_raising_exporter_counts_as_a_failed_batch(self) -> None:
        observed = ObservedExporter(_ScriptedExporter([RuntimeError("encode failed")]))
        with pytest.raises(RuntimeError):
            observed.export([])
        status = observed.status()
        assert status.last_result == "failed"
        assert status.batches_failed == 1

    def test_a_raising_exporter_does_not_break_the_batch_worker(self) -> None:
        scripted = _ScriptedExporter([RuntimeError("boom"), SpanExportResult.SUCCESS])
        runtime = build_tracing(
            TracingConfig(endpoint=ENDPOINT),
            service_version="1",
            exporter_factory=lambda mode: scripted,
        )
        try:
            for _ in range(2):
                with tracing.request_trace(
                    runtime.tracer_for(TraceMode.AD_HOC),
                    mode=TraceMode.AD_HOC,
                    max_attribute_chars=runtime.max_attribute_chars,
                    name="r",
                ):
                    pass
                runtime.flush()
            status = runtime.export_status(TraceMode.AD_HOC)
            assert status.batches_failed == 1
            assert status.spans_exported == 1
            assert status.last_result == "ok"
        finally:
            runtime.shutdown(timeout_seconds=2.0)

    def test_sdk_batch_worker_survives_an_exporter_exception(self) -> None:
        """Pins the SDK behavior ObservedExporter relies on by not catching.

        ObservedExporter lets an exception from the wrapped exporter continue
        to the SDK's batch worker. That is only safe if the worker contains
        it: the thread must stay alive and export the next batch.
        """
        stub = _RaisesFirstExporter()
        observed = ObservedExporter(stub)
        processor = BatchSpanProcessor(observed, schedule_delay_millis=60_000)
        provider = TracerProvider()
        provider.add_span_processor(processor)
        tracer = provider.get_tracer("test")
        try:
            # No pytest.raises anywhere here: an exception reaching the caller
            # from end() or force_flush() fails the test.
            tracer.start_span("first").end()
            assert processor.force_flush(5_000) is True
            assert stub.calls == 1
            assert observed.status().batches_failed == 1
            assert observed.status().last_result == "failed"

            tracer.start_span("second").end()
            assert processor.force_flush(5_000) is True
        finally:
            provider.shutdown()
        assert stub.calls == 2
        assert stub.exported == ["second"]
        status = observed.status()
        assert status.batches_failed == 1
        assert status.spans_exported == 1
        assert status.last_result == "ok"

    def test_shutdown_delegates(self) -> None:
        scripted = _ScriptedExporter([])
        ObservedExporter(scripted).shutdown()
        assert scripted.shutdown_called is True


class TestCheckEndpoint:
    """check_endpoint classifies one empty POST and never raises."""

    def _runtime(self, monkeypatch: pytest.MonkeyPatch, key: str | None = SECRET) -> Any:  # noqa: ANN401
        if key is None:
            monkeypatch.delenv("PHOENIX_API_KEY", raising=False)
        else:
            monkeypatch.setenv("PHOENIX_API_KEY", key)
        return build_tracing(
            TracingConfig(endpoint=ENDPOINT),
            service_version="1",
            exporter_factory=lambda mode: InMemorySpanExporter(),
        )

    @pytest.mark.parametrize(
        ("status_code", "outcome"),
        [(200, "ok"), (204, "ok"), (401, "auth"), (403, "auth"), (500, "error"), (415, "error")],
    )
    @respx.mock
    async def test_status_mapping(
        self, monkeypatch: pytest.MonkeyPatch, status_code: int, outcome: str
    ) -> None:
        route = respx.post(ENDPOINT).mock(return_value=httpx.Response(status_code))
        runtime = self._runtime(monkeypatch)
        try:
            check = await runtime.check_endpoint()
            assert check.outcome == outcome
            assert check.status_code == status_code
            assert check.checked_at is not None
            assert runtime.endpoint_check() == check
            request = route.calls.last.request
            assert request.content == b""
            assert request.headers["content-type"] == "application/x-protobuf"
            assert request.headers["authorization"] == f"Bearer {SECRET}"
        finally:
            runtime.shutdown(timeout_seconds=2.0)

    @respx.mock
    async def test_no_auth_header_without_a_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        route = respx.post(ENDPOINT).mock(return_value=httpx.Response(200))
        runtime = self._runtime(monkeypatch, key=None)
        try:
            await runtime.check_endpoint()
            assert "authorization" not in route.calls.last.request.headers
        finally:
            runtime.shutdown(timeout_seconds=2.0)

    @pytest.mark.parametrize(
        ("error", "outcome"),
        [
            (httpx.ReadTimeout("slow"), "timeout"),
            (httpx.ConnectTimeout("slow"), "timeout"),
            (httpx.ConnectError("refused"), "unreachable"),
            (httpx.RemoteProtocolError("garbage"), "unreachable"),
        ],
    )
    @respx.mock
    async def test_transport_failures(
        self, monkeypatch: pytest.MonkeyPatch, error: Exception, outcome: str
    ) -> None:
        respx.post(ENDPOINT).mock(side_effect=error)
        runtime = self._runtime(monkeypatch)
        try:
            check = await runtime.check_endpoint()
            assert check.outcome == outcome
            assert check.status_code is None
        finally:
            runtime.shutdown(timeout_seconds=2.0)


class TestShutdown:
    """shutdown flushes, then returns within its timeout whatever the exporter does."""

    def test_shutdown_flushes_queued_spans(self) -> None:
        mem = MemoryTracing()
        with mem.request():
            pass
        mem.runtime.shutdown(timeout_seconds=5.0)
        assert [s.name for s in mem.exporters[TraceMode.AD_HOC].get_finished_spans()] == [
            "golem.request"
        ]

    def test_shutdown_returns_within_timeout_when_the_exporter_hangs(self) -> None:
        release = threading.Event()

        class _Hanging(SpanExporter):
            def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
                release.wait(30)
                return SpanExportResult.FAILURE

            def shutdown(self) -> None:
                return None

        runtime = build_tracing(
            TracingConfig(endpoint=ENDPOINT),
            service_version="1",
            exporter_factory=lambda mode: _Hanging(),
        )
        try:
            with tracing.request_trace(
                runtime.tracer_for(TraceMode.AD_HOC),
                mode=TraceMode.AD_HOC,
                max_attribute_chars=runtime.max_attribute_chars,
                name="r",
            ):
                pass
            started = time.monotonic()
            runtime.shutdown(timeout_seconds=0.3)
            assert time.monotonic() - started < 2.0
        finally:
            release.set()

    def test_shutdown_twice_is_harmless(self) -> None:
        mem = MemoryTracing()
        mem.runtime.shutdown(timeout_seconds=2.0)
        mem.runtime.shutdown(timeout_seconds=2.0)
