"""Unit tests for the trace decision and the tracing ASGI middleware."""

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
import structlog
from openinference.semconv.trace import SpanAttributes
from opentelemetry.trace import StatusCode

from golem import tracing
from golem.api.tracing_middleware import (
    TraceDecision,
    TracingMiddleware,
    decide_trace,
)
from golem.tracing import TraceMode
from tests.tracing.support import MemoryTracing, attrs

CHAT = "/v1/chat/completions"


def _decide(**overrides: Any) -> TraceDecision:  # noqa: ANN401
    args: dict[str, Any] = {
        "method": "POST",
        "path": CHAT,
        "available": True,
        "switch_on": False,
        "task_header": None,
        "force_header": None,
    }
    args.update(overrides)
    return decide_trace(**args)


class TestDecideTrace:
    """The rules of the trace decision, first match wins."""

    @pytest.mark.parametrize(
        ("method", "path"),
        [("GET", CHAT), ("POST", "/"), ("GET", "/health"), ("POST", "/tracing/on")],
    )
    def test_rule_1_only_chat_completions(self, method: str, path: str) -> None:
        decision = _decide(method=method, path=path, switch_on=True, force_header="1")
        assert decision == TraceDecision(mode=None, reason="not_chat")

    def test_rule_2_unavailable(self) -> None:
        decision = _decide(available=False, switch_on=True, force_header="1")
        assert decision == TraceDecision(mode=None, reason="unavailable")

    @pytest.mark.parametrize("task", ["title_generation", "tags_generation", "x"])
    def test_rule_3_background_task_beats_force_and_switch(self, task: str) -> None:
        decision = _decide(task_header=task, force_header="1", switch_on=True)
        assert decision == TraceDecision(mode=None, reason="background_task")

    @pytest.mark.parametrize("blank", ["", "   "])
    def test_blank_task_header_is_not_a_background_task(self, blank: str) -> None:
        assert _decide(task_header=blank, switch_on=True).mode is TraceMode.AD_HOC

    @pytest.mark.parametrize("value", ["1", "true", "TRUE", " True "])
    def test_rule_4_forced(self, value: str) -> None:
        decision = _decide(force_header=value)
        assert decision == TraceDecision(mode=TraceMode.EVAL, reason="forced")

    def test_force_beats_switch(self) -> None:
        assert _decide(force_header="1", switch_on=True).mode is TraceMode.EVAL

    @pytest.mark.parametrize("value", ["0", "false", "yes", "", "on"])
    def test_other_force_values_do_not_force(self, value: str) -> None:
        assert _decide(force_header=value) == TraceDecision(mode=None, reason="switch_off")

    def test_rule_5_switch_on(self) -> None:
        assert _decide(switch_on=True) == TraceDecision(mode=TraceMode.AD_HOC, reason="switch_on")

    def test_rule_6_otherwise(self) -> None:
        assert _decide() == TraceDecision(mode=None, reason="switch_off")


def _scope(
    mem: MemoryTracing | None,
    *,
    method: str = "POST",
    path: str = CHAT,
    headers: list[tuple[bytes, bytes]] | None = None,
) -> dict[str, Any]:
    state = SimpleNamespace() if mem is None else SimpleNamespace(tracing=mem.runtime)
    return {
        "type": "http",
        "method": method,
        "path": path,
        "headers": headers or [],
        "app": SimpleNamespace(state=state),
    }


async def _receive() -> dict[str, Any]:
    return {"type": "http.request"}


class _Downstream:
    """A downstream ASGI app that records what it saw and answers 200."""

    def __init__(self, status: int = 200, error: Exception | None = None) -> None:
        self.status = status
        self.error = error
        self.active: bool | None = None
        self.trace_id: str | None = None
        self.bound_trace_id: object = None
        self.mode: TraceMode | None = None

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:  # noqa: ANN401
        self.active = tracing.is_active()
        self.trace_id = tracing.current_trace_id()
        self.mode = tracing.current_mode()
        self.bound_trace_id = structlog.contextvars.get_contextvars().get("trace_id")
        if self.error is not None:
            raise self.error
        await send({"type": "http.response.start", "status": self.status, "headers": []})
        await send({"type": "http.response.body", "body": b""})


async def _run(downstream: _Downstream, scope: dict[str, Any]) -> list[dict[str, Any]]:
    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    await TracingMiddleware(downstream)(scope, _receive, send)
    return sent


def _response_headers(sent: list[dict[str, Any]]) -> dict[bytes, bytes]:
    return dict(sent[0]["headers"])


@pytest.fixture
def mem() -> Iterator[MemoryTracing]:
    """An in-memory tracing runtime with the switch off."""
    memory = MemoryTracing()
    yield memory
    memory.close()


class TestTracingMiddleware:
    """The middleware owns the root span, the response header and the log binding."""

    async def test_untraced_request_is_untouched(self, mem: MemoryTracing) -> None:
        downstream = _Downstream()
        sent = await _run(downstream, _scope(mem))
        assert downstream.active is False
        assert downstream.bound_trace_id is None
        assert b"x-golem-trace-id" not in _response_headers(sent)
        assert mem.spans() == []
        assert mem.spans(TraceMode.EVAL) == []

    async def test_no_runtime_on_app_state_is_untraced(self) -> None:
        downstream = _Downstream()
        sent = await _run(downstream, _scope(None, headers=[(b"x-golem-trace", b"1")]))
        assert downstream.active is False
        assert b"x-golem-trace-id" not in _response_headers(sent)

    async def test_switch_on_request_is_traced_ad_hoc(self, mem: MemoryTracing) -> None:
        mem.runtime.set_enabled(True)
        structlog.contextvars.bind_contextvars(correlation_id="cid-7")
        try:
            downstream = _Downstream()
            sent = await _run(
                downstream,
                _scope(
                    mem,
                    headers=[
                        (b"X-OpenWebUI-Chat-Id", b"chat-42"),
                        (b"x-openwebui-message-id", b"msg-9"),
                    ],
                ),
            )
        finally:
            structlog.contextvars.clear_contextvars()
        assert downstream.active is True
        assert downstream.mode is TraceMode.AD_HOC
        trace_id = downstream.trace_id
        assert trace_id is not None
        assert _response_headers(sent)[b"x-golem-trace-id"] == trace_id.encode()
        # Bound for log records inside the request, gone after it.
        assert downstream.bound_trace_id == trace_id
        assert "trace_id" not in structlog.contextvars.get_contextvars()
        assert tracing.is_active() is False

        root = mem.one("golem.request")
        got = attrs(root)
        assert got[SpanAttributes.SESSION_ID] == "chat-42"
        assert got[SpanAttributes.TAG_TAGS] == ("adhoc",)
        assert got["golem.trace.mode"] == "adhoc"
        assert got["golem.correlation_id"] == "cid-7"
        assert got["golem.openwebui.message_id"] == "msg-9"
        assert got["http.response.status_code"] == 200
        assert mem.spans(TraceMode.EVAL) == []

    async def test_forced_request_goes_to_the_eval_project(self, mem: MemoryTracing) -> None:
        downstream = _Downstream()
        sent = await _run(downstream, _scope(mem, headers=[(b"X-Golem-Trace", b"true")]))
        assert downstream.mode is TraceMode.EVAL
        assert b"x-golem-trace-id" in _response_headers(sent)
        root = mem.one("golem.request", TraceMode.EVAL)
        got = attrs(root)
        assert got[SpanAttributes.TAG_TAGS] == ("eval",)
        assert got["golem.trace.mode"] == "eval"
        assert SpanAttributes.SESSION_ID not in got
        assert mem.spans() == []

    async def test_background_task_is_never_traced(self, mem: MemoryTracing) -> None:
        mem.runtime.set_enabled(True)
        downstream = _Downstream()
        sent = await _run(
            downstream,
            _scope(
                mem,
                headers=[(b"x-openwebui-task", b"title_generation"), (b"x-golem-trace", b"1")],
            ),
        )
        assert downstream.active is False
        assert b"x-golem-trace-id" not in _response_headers(sent)
        assert mem.spans() == []
        assert mem.spans(TraceMode.EVAL) == []

    @pytest.mark.parametrize(
        ("method", "path"), [("GET", "/health"), ("GET", "/"), ("GET", "/v1/models")]
    )
    async def test_other_routes_are_never_traced(
        self, mem: MemoryTracing, method: str, path: str
    ) -> None:
        mem.runtime.set_enabled(True)
        downstream = _Downstream()
        await _run(
            downstream, _scope(mem, method=method, path=path, headers=[(b"x-golem-trace", b"1")])
        )
        assert downstream.active is False
        assert mem.spans() == []
        assert mem.spans(TraceMode.EVAL) == []

    async def test_non_http_scope_passes_through(self, mem: MemoryTracing) -> None:
        mem.runtime.set_enabled(True)
        seen: list[str] = []

        async def downstream(scope: Any, receive: Any, send: Any) -> None:  # noqa: ANN401
            seen.append(scope["type"])

        await TracingMiddleware(downstream)({"type": "lifespan"}, _receive, _receive)  # type: ignore[arg-type]
        assert seen == ["lifespan"]
        assert mem.spans() == []

    async def test_unhandled_error_marks_the_root_span(self, mem: MemoryTracing) -> None:
        mem.runtime.set_enabled(True)
        with pytest.raises(RuntimeError, match="kaboom"):
            await _run(_Downstream(error=RuntimeError("kaboom")), _scope(mem))
        root = mem.one("golem.request")
        assert root.status.status_code is StatusCode.ERROR
        assert "trace_id" not in structlog.contextvars.get_contextvars()
        assert tracing.is_active() is False

    async def test_error_status_code_is_recorded(self, mem: MemoryTracing) -> None:
        mem.runtime.set_enabled(True)
        await _run(_Downstream(status=404), _scope(mem))
        assert attrs(mem.one("golem.request"))["http.response.status_code"] == 404

    async def test_decision_is_logged_at_debug_for_chat_requests_only(
        self, mem: MemoryTracing, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level("DEBUG", logger="golem.api.tracing_middleware"):
            await _run(
                _Downstream(),
                _scope(
                    mem,
                    headers=[
                        (b"x-openwebui-task", b"tags_generation"),
                        (b"x-openwebui-chat-id", b"c"),
                    ],
                ),
            )
            await _run(_Downstream(), _scope(mem, method="GET", path="/health"))
        records = [r for r in caplog.records if r.getMessage() == "trace decision"]
        assert len(records) == 1
        record = records[0]
        assert record.decision == "none"  # type: ignore[attr-defined]
        assert record.reason == "background_task"  # type: ignore[attr-defined]
        assert record.openwebui_task == "tags_generation"  # type: ignore[attr-defined]
        assert record.has_chat_id is True  # type: ignore[attr-defined]
