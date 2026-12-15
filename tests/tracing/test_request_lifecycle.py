"""Integration tests: the trace decision, root span and trace id on real requests.

Drives the FastAPI app through httpx's ASGI transport with a scripted LLM
client and an in-memory trace exporter. No network.
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
import structlog
from httpx import ASGITransport, AsyncClient
from langchain_core.messages import AIMessage, HumanMessage
from openinference.semconv.trace import SpanAttributes
from opentelemetry.trace import StatusCode

from golem import tracing
from golem.agent.graph import build_react_graph
from golem.api.app import _stream_graph, create_app
from golem.api.dependencies import setup_dependencies, teardown_dependencies
from golem.config import BackendConfig, GolemConfig, TopologyConfig, TopologyLimits
from golem.health.probes import BackendHealth, BackendInfo, BackendState
from golem.llm.router import ModelRouter
from golem.tools.registry import ToolRegistry
from golem.tracing import TraceMode
from tests.conftest import make_scripted_client
from tests.tracing.support import MemoryTracing, attrs

CHAT = "/v1/chat/completions"


class _ScriptedProbe:
    """A probe strategy returning a fixed sample without any network."""

    async def probe(self, client: object, base_url: str, previous: object) -> BackendHealth:
        return BackendHealth(
            state=BackendState.IDLE,
            probe_latency_ms=1.0,
            checked_at=0.0,
            info=BackendInfo(version="b1234", model_name="served-model", context_tokens=32768),
        )


def make_config() -> GolemConfig:
    """A config with one react topology on one mock backend."""
    return GolemConfig(
        backends={
            "mock": BackendConfig(
                url="http://mock/v1",
                model_name="mock-model",
                capabilities=frozenset({"text"}),
                server_type="llama-server",
            )
        },
        topologies={
            "mock": TopologyConfig(
                display_name="Mock Topology",
                builder="react",
                role_backends={"default": "mock"},
                limits=TopologyLimits(max_llm_calls=5),
            )
        },
        tools_manifest=["golem.tools.calculator.CalculatorTool"],
        project_context_file=None,
    )


class TracedApp:
    """A FastAPI app wired to a scripted client and an in-memory tracing runtime."""

    def __init__(self, app: Any, mem: MemoryTracing, client: AsyncClient) -> None:  # noqa: ANN401
        self.app = app
        self.mem = mem
        self.client = client

    async def chat(
        self,
        content: Any = "what is 6 times 7",  # noqa: ANN401
        *,
        headers: dict[str, str] | None = None,
        stream: bool = False,
        model: str = "mock",
    ) -> Any:  # noqa: ANN401
        """POST one chat completion request."""
        return await self.client.post(
            CHAT,
            json={
                "model": model,
                "stream": stream,
                "messages": [
                    {"role": "system", "content": "client system prompt"},
                    {"role": "user", "content": content},
                ],
            },
            headers=headers or {},
        )


@pytest.fixture
async def traced() -> AsyncIterator[TracedApp]:
    """A traced app whose scripted backend answers ``42`` to every request."""
    mem = MemoryTracing()
    config = make_config()
    mock_client = make_scripted_client([AIMessage(content="42") for _ in range(8)])
    # The health monitor keys backends by the client's own name.
    mock_client.name = "mock"
    app = create_app(config=config)
    with patch("golem.api.dependencies.LLMClient", return_value=mock_client):
        await setup_dependencies(
            app,
            config=config,
            probe_factory=lambda _server_type: _ScriptedProbe(),
            tracing=mem.runtime,
        )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield TracedApp(app, mem, client)
    await teardown_dependencies(app)


def _roots(mem: MemoryTracing, mode: TraceMode) -> list[Any]:  # noqa: ANN401
    return [s for s in mem.spans(mode) if s.parent is None]


class TestUntraced:
    """With the switch off and no force header nothing is traced."""

    async def test_no_header_and_nothing_exported(self, traced: TracedApp) -> None:
        response = await traced.chat()
        assert response.status_code == 200
        assert "x-golem-trace-id" not in response.headers
        assert traced.mem.spans() == []
        assert traced.mem.spans(TraceMode.EVAL) == []

    async def test_health_models_and_status_page_are_never_traced(self, traced: TracedApp) -> None:
        traced.mem.runtime.set_enabled(True)
        for path in ("/health", "/", "/v1/models"):
            response = await traced.client.get(path, headers={"x-golem-trace": "1"})
            assert response.status_code == 200
            assert "x-golem-trace-id" not in response.headers
        assert traced.mem.spans() == []
        assert traced.mem.spans(TraceMode.EVAL) == []

    async def test_background_task_is_not_traced_even_when_forced(self, traced: TracedApp) -> None:
        traced.mem.runtime.set_enabled(True)
        response = await traced.chat(
            headers={"x-openwebui-task": "title_generation", "x-golem-trace": "1"}
        )
        assert response.status_code == 200
        assert "x-golem-trace-id" not in response.headers
        assert traced.mem.spans() == []
        assert traced.mem.spans(TraceMode.EVAL) == []


class TestSwitchOn:
    """A switch-on request exports one root span to the ad hoc project."""

    async def test_root_span_identity_and_content(self, traced: TracedApp) -> None:
        traced.mem.runtime.set_enabled(True)
        response = await traced.chat(
            headers={"x-openwebui-chat-id": "chat-1", "x-request-id": "cid-abc"}
        )
        assert response.status_code == 200
        roots = _roots(traced.mem, TraceMode.AD_HOC)
        assert len(roots) == 1
        root = roots[0]
        assert root.name == "golem.mock"
        assert response.headers["x-golem-trace-id"] == format(root.context.trace_id, "032x")
        assert _roots(traced.mem, TraceMode.EVAL) == []

        got = attrs(root)
        assert got[SpanAttributes.OPENINFERENCE_SPAN_KIND] == "AGENT"
        assert got[SpanAttributes.SESSION_ID] == "chat-1"
        assert got[SpanAttributes.TAG_TAGS] == ("adhoc",)
        assert got[SpanAttributes.AGENT_NAME] == "Mock Topology"
        assert got["golem.trace.mode"] == "adhoc"
        assert got["golem.correlation_id"] == "cid-abc"
        assert got["golem.topology"] == "mock"
        assert got["golem.builder"] == "react"
        assert got["golem.stream"] is False
        assert isinstance(got["golem.thread_id"], str)
        assert got["golem.thread_id"] != "cid-abc"
        assert got[SpanAttributes.INPUT_VALUE] == "what is 6 times 7"
        assert got[SpanAttributes.OUTPUT_VALUE] == "42"
        assert got["http.response.status_code"] == 200

        # The client system prompt is captured as-is (decision 15).
        messages = json.loads(got["golem.request.messages"])
        assert messages[0] == {"role": "system", "content": "client system prompt"}
        assert messages[1] == {"role": "user", "content": "what is 6 times 7"}

    async def test_metadata(self, traced: TracedApp) -> None:
        traced.mem.runtime.set_enabled(True)
        await traced.chat()
        metadata = json.loads(
            attrs(_roots(traced.mem, TraceMode.AD_HOC)[0])[SpanAttributes.METADATA]
        )
        assert isinstance(metadata["golem_version"], str)
        assert metadata["topology"] == "mock"
        assert metadata["role_backends"] == {"default": "mock"}
        assert metadata["limits"]["max_llm_calls"] == 5
        assert metadata["config_sha256"] is None
        assert metadata["backends"] == {
            "mock": {
                "model_name": "mock-model",
                "server_type": "llama-server",
                "served_model": "served-model",
                "server_version": "b1234",
                "context_tokens": 32768,
            }
        }

    async def test_run_summary_and_usage_attributes(self, traced: TracedApp) -> None:
        traced.mem.runtime.set_enabled(True)
        await traced.chat()
        got = attrs(_roots(traced.mem, TraceMode.AD_HOC)[0])
        assert got["golem.stopped_on_limit"] is False
        for absent in ("golem.direct", "golem.rounds", "golem.stop_reason", "golem.findings.ok"):
            assert absent not in got
        # The scripted client is a mock, so nothing reaches the usage tally.
        assert got["golem.usage.llm_calls"] == 0
        assert got["golem.usage.total_tokens"] == 0
        assert got["golem.usage.prompt_tokens"] == 0
        assert got["golem.usage.completion_tokens"] == 0
        assert got["golem.usage.calls_without_usage"] == 0
        # Token count attributes of the LLM convention stay off the root.
        assert SpanAttributes.LLM_TOKEN_COUNT_TOTAL not in got

    async def test_image_content_is_replaced_in_the_trace(self, traced: TracedApp) -> None:
        traced.mem.runtime.set_enabled(True)
        data_uri = "data:image/png;base64," + "Q" * 4000
        await traced.chat(
            [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ]
        )
        got = attrs(_roots(traced.mem, TraceMode.AD_HOC)[0])
        assert "QQQQ" not in got["golem.request.messages"]
        assert "QQQQ" not in got[SpanAttributes.INPUT_VALUE]
        assert f"[image: {len(data_uri)} chars]" in got[SpanAttributes.INPUT_VALUE]

    async def test_unknown_model_keeps_the_generic_name_and_status(
        self, traced: TracedApp
    ) -> None:
        traced.mem.runtime.set_enabled(True)
        response = await traced.chat(model="nope")
        assert response.status_code == 404
        assert "x-golem-trace-id" in response.headers
        root = _roots(traced.mem, TraceMode.AD_HOC)[0]
        assert root.name == "golem.request"
        assert attrs(root)["http.response.status_code"] == 404

    async def test_trace_id_is_on_log_records_inside_the_request_only(
        self, traced: TracedApp, caplog: pytest.LogCaptureFixture
    ) -> None:
        seen: list[object] = []

        class _Capture(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                if record.getMessage() == "graph invoke":
                    seen.append(structlog.contextvars.get_contextvars().get("trace_id"))

        handler = _Capture()
        app_logger = logging.getLogger("golem.api.app")
        app_logger.addHandler(handler)
        previous = app_logger.level
        app_logger.setLevel(logging.INFO)
        try:
            traced.mem.runtime.set_enabled(True)
            response = await traced.chat()
        finally:
            app_logger.removeHandler(handler)
            app_logger.setLevel(previous)
        assert seen == [response.headers["x-golem-trace-id"]]
        assert "trace_id" not in structlog.contextvars.get_contextvars()


class TestRootStatus:
    """The root span's status follows the response."""

    async def test_200_response_ends_ok(self, traced: TracedApp) -> None:
        traced.mem.runtime.set_enabled(True)
        response = await traced.chat()
        assert response.status_code == 200
        assert _roots(traced.mem, TraceMode.AD_HOC)[0].status.status_code is StatusCode.OK

    async def test_status_400_or_above_ends_error(self, traced: TracedApp) -> None:
        traced.mem.runtime.set_enabled(True)
        response = await traced.chat(model="nope")
        assert response.status_code == 404
        status = _roots(traced.mem, TraceMode.AD_HOC)[0].status
        assert status.status_code is StatusCode.ERROR
        assert status.description == "HTTP 404"

    async def test_streamed_request_that_completes_ends_ok(self, traced: TracedApp) -> None:
        traced.mem.runtime.set_enabled(True)
        response = await traced.chat(stream=True)
        assert response.status_code == 200
        assert response.text.rstrip().endswith("[DONE]")
        spans = traced.mem.spans()
        assert len(spans) > 1
        assert {s.status.status_code for s in spans} == {StatusCode.OK}

    async def test_client_disconnect_leaves_the_root_unset(self) -> None:
        """Pinned as it was before OK was added: a disconnect is not a success."""
        mem = MemoryTracing(enabled=True)
        config = make_config()
        started = asyncio.Event()

        async def never_returns(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            started.set()
            await asyncio.sleep(30)

        mock_client = make_scripted_client([])
        mock_client.chat = AsyncMock(side_effect=never_returns)
        mock_client.name = "mock"
        app = create_app(config=config)
        with patch("golem.api.dependencies.LLMClient", return_value=mock_client):
            await setup_dependencies(
                app,
                config=config,
                probe_factory=lambda _server_type: _ScriptedProbe(),
                tracing=mem.runtime,
            )
        body = json.dumps(
            {"model": "mock", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
        ).encode()
        delivered = False

        async def receive() -> dict[str, Any]:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}
            await started.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            return None

        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "path": CHAT,
            "raw_path": CHAT.encode(),
            "query_string": b"",
            "root_path": "",
            "headers": [(b"content-type", b"application/json")],
            "client": ("test", 1),
            "server": ("test", 80),
            "scheme": "http",
            "app": app,
        }
        try:
            await app(scope, receive, send)
            root = _roots(mem, TraceMode.AD_HOC)[0]
            assert attrs(root)["golem.client_disconnected"] is True
            assert root.status.status_code is StatusCode.UNSET
        finally:
            await teardown_dependencies(app)


class TestForced:
    """A forced request goes to the eval project whatever the switch says."""

    async def test_forced_request_goes_to_the_eval_exporter(self, traced: TracedApp) -> None:
        response = await traced.chat(headers={"X-Golem-Trace": "1"})
        assert response.status_code == 200
        roots = _roots(traced.mem, TraceMode.EVAL)
        assert len(roots) == 1
        assert roots[0].name == "golem.mock"
        assert attrs(roots[0])[SpanAttributes.TAG_TAGS] == ("eval",)
        assert response.headers["x-golem-trace-id"] == format(roots[0].context.trace_id, "032x")
        assert _roots(traced.mem, TraceMode.AD_HOC) == []


class TestStreaming:
    """The streaming path carries the same root span."""

    async def test_streaming_request_root_span(self, traced: TracedApp) -> None:
        traced.mem.runtime.set_enabled(True)
        response = await traced.chat(stream=True)
        assert response.status_code == 200
        assert "42" in response.text
        root = _roots(traced.mem, TraceMode.AD_HOC)[0]
        assert response.headers["x-golem-trace-id"] == format(root.context.trace_id, "032x")
        got = attrs(root)
        assert root.name == "golem.mock"
        assert got["golem.stream"] is True
        assert got[SpanAttributes.OUTPUT_VALUE] == "42"
        assert got["golem.stopped_on_limit"] is False
        assert got["golem.usage.llm_calls"] == 0
        assert "golem.client_disconnected" not in got


def _graph_with_client(client: Any) -> Any:  # noqa: ANN401
    config = make_config()
    router = ModelRouter(clients={"mock": client}, configs=config.backends)
    return build_react_graph(ToolRegistry(), router, config.topologies["mock"], config)


def _initial_state() -> dict[str, Any]:
    return {
        "messages": [HumanMessage(content="hello")],
        "status_updates": [],
        "correlation_id": "cid",
        "budget_usage": {"llm_calls": 0, "tool_calls": 0, "total_tokens": 0},
    }


class TestStreamGraphEdges:
    """Disconnects and swallowed graph errors are marked on the root span."""

    async def test_disconnect_marks_the_root_span(self) -> None:
        mem = MemoryTracing()
        started = asyncio.Event()

        async def never_returns(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            started.set()
            await asyncio.sleep(30)

        client = make_scripted_client([])
        client.chat = AsyncMock(side_effect=never_returns)
        graph = _graph_with_client(client)

        async def consume() -> None:
            async for _ in _stream_graph(graph, _initial_state(), "thread", "cid"):
                pass

        try:
            with mem.request():
                task = asyncio.create_task(consume())
                await started.wait()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            got = attrs(mem.one("golem.request"))
            assert got["golem.client_disconnected"] is True
            # Usage is still recorded for a run the client abandoned.
            assert got["golem.usage.llm_calls"] == 0
        finally:
            mem.close()

    async def test_swallowed_graph_error_is_recorded_on_the_root(self) -> None:
        mem = MemoryTracing()
        client = make_scripted_client([])
        client.chat = AsyncMock(side_effect=RuntimeError("backend exploded"))
        graph = _graph_with_client(client)
        try:
            with mem.request():
                chunks = [c async for c in _stream_graph(graph, _initial_state(), "thread", "cid")]
            assert chunks[-1].rstrip().endswith("[DONE]")
            # The stream carries the fixed failure text, never the exception's.
            assert "Something went wrong inside Golem." in chunks[-2]
            assert "Reference: cid" in chunks[-2]
            assert "backend exploded" not in "".join(chunks)
            root = mem.one("golem.request")
            assert root.status.status_code is StatusCode.ERROR
            assert any(e.name == "exception" for e in root.events)
            assert attrs(root)["golem.failure.kind"] == "internal_error"
            assert "golem.client_disconnected" not in attrs(root)
        finally:
            mem.close()

    async def test_untraced_stream_is_unchanged(self) -> None:
        graph = _graph_with_client(make_scripted_client([AIMessage(content="hi")]))
        assert tracing.is_active() is False
        chunks = [c async for c in _stream_graph(graph, _initial_state(), "thread", "cid")]
        assert "hi" in "".join(chunks)
