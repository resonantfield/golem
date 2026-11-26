"""Integration tests: FastAPI app with a mock LLM backend.

Uses httpx.AsyncClient in ASGI mode to send real HTTP requests to the
app without starting a server process.

Note: ASGITransport does not trigger the ASGI lifespan, so we manually
call setup_dependencies to populate app.state before issuing requests.
"""

import json
import logging
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient
from langchain_core.messages import AIMessage, HumanMessage

from golem.agent.research.graph import CONTINUATION_MARKER, parse_continuation
from golem.api.app import _convert_messages, create_app
from golem.api.dependencies import setup_dependencies, teardown_dependencies
from golem.config import BackendConfig, ConfigSource, GolemConfig, TopologyConfig, TopologyLimits
from golem.health.models import HealthState, HealthStatus
from golem.health.monitor import HealthMonitor
from golem.health.probes import BackendHealth, BackendState
from golem.status import StatusEvent
from tests.conftest import make_scripted_client


def _idle(state: BackendState = BackendState.IDLE) -> BackendHealth:
    return BackendHealth(state=state, probe_latency_ms=1.0, checked_at=0.0)


class _ScriptedProbe:
    """A probe strategy returning a fixed sample without any network."""

    def __init__(self, sample: BackendHealth) -> None:
        self._sample = sample

    async def probe(self, client: object, base_url: str, previous: object) -> BackendHealth:
        return self._sample


def _idle_probe_factory() -> object:
    """A probe_factory that reports every backend IDLE (available) with no network."""
    return lambda _server_type: _ScriptedProbe(_idle())


def _make_config() -> GolemConfig:
    backend = BackendConfig(
        url="http://mock/v1",
        model_name="mock-model",
        capabilities=frozenset({"text"}),
        server_type="llama-server",
    )
    topology = TopologyConfig(
        display_name="Mock Topology",
        builder="react",
        role_backends={"default": "mock"},
        limits=TopologyLimits(max_llm_calls=5),
    )
    return GolemConfig(
        backends={"mock": backend},
        topologies={"mock": topology},
        tools_manifest=[
            "golem.tools.datetime_tool.DatetimeTool",
            "golem.tools.calculator.CalculatorTool",
        ],
        project_context_file=None,
    )


@pytest.fixture
async def app_client() -> AsyncIterator[AsyncClient]:
    """FastAPI app with state populated and an httpx async client."""
    config = _make_config()
    mock_client = make_scripted_client([AIMessage(content="42")])

    app = create_app(config=config)
    with patch("golem.api.dependencies.LLMClient", return_value=mock_client):
        await setup_dependencies(app, config=config, probe_factory=_idle_probe_factory())

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client

    await teardown_dependencies(app)


async def _build_app(responses: list[AIMessage]) -> Any:  # noqa: ANN401
    """Build an app with a scripted mock client and populate its state."""
    config = _make_config()
    mock_client = make_scripted_client(responses)
    app = create_app(config=config)
    with patch("golem.api.dependencies.LLMClient", return_value=mock_client):
        await setup_dependencies(app, config=config, probe_factory=_idle_probe_factory())
    return app


class _FakeComponent:
    """Minimal HealthCheckable whose .health drives the monitor."""

    def __init__(self, name: str, state: HealthState) -> None:
        self.name = name
        self._health = HealthStatus(status=state, checked_at=datetime.now(UTC))

    @property
    def health(self) -> HealthStatus:
        return self._health

    async def health_check(self, timeout: float | None = None) -> HealthStatus:
        return self._health


class _FakeBackend:
    """Minimal ProbeableBackend keyed by name for scripted probing."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.server_type = name  # keys the scripted probe_factory
        self.health_base_url = "http://fake"


async def _app_with_monitor(
    backend_states: dict[str, BackendState],
    tools: list[_FakeComponent],
) -> Any:  # noqa: ANN401
    """Build an app whose /health monitor is in a fixed, fake state.

    Backends are probed by a scripted strategy (no network); tools keep their
    ``health_check``. ``app.state.health_monitor`` is set directly since
    ASGITransport does not run the lifespan.
    """
    app = create_app(config=_make_config())
    backends = [_FakeBackend(name) for name in backend_states]
    probes = {name: _ScriptedProbe(_idle(state)) for name, state in backend_states.items()}
    monitor = HealthMonitor(
        backends, tools, interval=30.0, timeout=5.0, probe_factory=lambda st: probes[st]
    )
    await monitor.check_all()
    app.state.health_monitor = monitor
    return app


# ---------------------------------------------------------------------------
# Invocation-boundary logging and server-generated thread ids
# ---------------------------------------------------------------------------


class _HeartbeatGraph:
    """A fake compiled graph: emits N identical status events, then a final msg."""

    def __init__(self, event: StatusEvent, count: int, final_content: str) -> None:
        self._event = event
        self._count = count
        self._final = final_content

    async def astream(
        self, initial_state: object, config: object, stream_mode: str
    ) -> AsyncIterator[StatusEvent]:
        for _ in range(self._count):
            yield self._event

    async def aget_state(self, config: object) -> Any:  # noqa: ANN401
        return type("_Snap", (), {"values": {"messages": [AIMessage(content=self._final)]}})()


async def test_stream_collapses_repeated_heartbeats_to_keepalives() -> None:
    """Single heartbeat line: repeated identical status lines become one visible
    line per phase plus SSE keepalive comments, not a stack of visible lines."""
    from golem.api.app import _stream_graph

    beat = StatusEvent(
        agent_name="Supervisor",
        agent_role="supervisor",
        event_type="synthesizing",
        summary="Writing the research report.",
        correlation_id="c",
    )
    graph = _HeartbeatGraph(beat, count=5, final_content="the report")
    chunks = [chunk async for chunk in _stream_graph(graph, {}, "tid", "c")]

    visible = [c for c in chunks if "Writing the research report." in c]
    keepalives = [c for c in chunks if c.startswith(": ")]
    assert len(visible) == 1  # one visible line for the phase
    assert len(keepalives) == 4  # the remaining four beats are keepalive comments


async def test_thread_id_is_server_generated_and_invoke_event_carries_keys(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Thread isolation and invoke logging: the checkpointer thread_id is a fresh
    server id per invocation, never the client x-request-id, and differs across
    two invocations with identical headers. The 'graph invoke' event carries the
    sorted input-state key list."""
    app = await _build_app([AIMessage(content="one"), AIMessage(content="two")])
    pinned = "client-pinned-request-id"
    body = {"model": "mock", "messages": [{"role": "user", "content": "hi"}]}
    headers = {"x-request-id": pinned}

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        with caplog.at_level(logging.INFO, logger="golem.api.app"):
            await client.post("/v1/chat/completions", json=body, headers=headers)
            await client.post("/v1/chat/completions", json=body, headers=headers)
    await teardown_dependencies(app)

    invokes = [r for r in caplog.records if r.getMessage() == "graph invoke"]
    assert len(invokes) == 2
    thread_ids = [r.thread_id for r in invokes]
    assert pinned not in thread_ids  # never adopts the client-supplied id
    assert thread_ids[0] != thread_ids[1]  # a fresh id per invocation
    # The event carries the sorted key list of the input state (keys only).
    assert "messages" in invokes[0].state_keys
    assert invokes[0].state_keys == sorted(invokes[0].state_keys)


# ---------------------------------------------------------------------------
# GET / (status page)
# ---------------------------------------------------------------------------


async def test_status_page_returns_html(app_client: AsyncClient) -> None:
    resp = await app_client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Golem" in resp.text


async def test_status_page_shows_the_loaded_config(app_client: AsyncClient) -> None:
    resp = await app_client.get("/")
    assert "Backend configuration" in resp.text
    assert "http://mock/v1" in resp.text
    assert "Mock Topology" in resp.text
    assert "max_llm_calls: 5" in resp.text


async def test_status_page_shows_config_provenance() -> None:
    app = await _build_app([AIMessage(content="unused")])
    app.state.config_source = ConfigSource(
        path=Path("/app/golem.yaml"),
        modified_at=datetime(2026, 11, 4, 11, 58, 2, tzinfo=UTC),
        loaded_at=datetime(2026, 11, 4, 11, 59, 0, tzinfo=UTC),
    )
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/")
        assert "/app/golem.yaml" in resp.text
        assert "modified 2026-11-04 11:58:02 UTC" in resp.text
    finally:
        await teardown_dependencies(app)


async def test_status_page_not_in_openapi_schema(app_client: AsyncClient) -> None:
    schema = (await app_client.get("/openapi.json")).json()
    assert "/" not in schema["paths"]


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------


async def test_health_returns_200(app_client: AsyncClient) -> None:
    resp = await app_client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] in ("ok", "degraded")


async def test_health_has_components_key(app_client: AsyncClient) -> None:
    resp = await app_client.get("/health")
    body = resp.json()
    assert "components" in body
    # The mock backend is registered with the monitor and surfaces in components.
    assert "mock-backend" in body["components"]
    assert body["components"]["mock-backend"]["status"] == "available"
    assert body["status"] == "ok"


async def test_health_endpoint_down_tool_does_not_degrade() -> None:
    app = await _app_with_monitor(
        {"qwen-27b": BackendState.IDLE},
        [_FakeComponent("web_search", HealthState.UNAVAILABLE)],
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["components"]["web_search"]["status"] == "unavailable"


async def test_health_endpoint_down_backend_is_degraded() -> None:
    app = await _app_with_monitor(
        {"qwen-27b": BackendState.DEAD},
        [],
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "degraded"


# ---------------------------------------------------------------------------
# Correlation ID middleware
# ---------------------------------------------------------------------------


async def test_response_carries_request_id_header(app_client: AsyncClient) -> None:
    resp = await app_client.get("/health")
    assert resp.headers.get("x-request-id")


async def test_inbound_request_id_is_echoed(app_client: AsyncClient) -> None:
    resp = await app_client.get("/health", headers={"x-request-id": "my-id-123"})
    assert resp.headers.get("x-request-id") == "my-id-123"


# ---------------------------------------------------------------------------
# /v1/models
# ---------------------------------------------------------------------------


async def test_list_models_returns_200(app_client: AsyncClient) -> None:
    resp = await app_client.get("/v1/models")
    assert resp.status_code == 200


async def test_list_models_object_is_list(app_client: AsyncClient) -> None:
    resp = await app_client.get("/v1/models")
    assert resp.json()["object"] == "list"


async def test_list_models_contains_topology_display_name(app_client: AsyncClient) -> None:
    resp = await app_client.get("/v1/models")
    ids = [m["id"] for m in resp.json()["data"]]
    assert "Mock Topology" in ids


# ---------------------------------------------------------------------------
# /v1/chat/completions -- blocking
# ---------------------------------------------------------------------------


async def test_chat_completions_blocking_200() -> None:
    app = await _build_app([AIMessage(content="The answer is 42.")])
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "mock",
                "messages": [{"role": "user", "content": "What is 6*7?"}],
                "stream": False,
            },
        )
    assert resp.status_code == 200


async def test_chat_completions_blocking_has_choices() -> None:
    app = await _build_app([AIMessage(content="42")])
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "mock",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
    body = resp.json()
    assert "choices" in body
    assert body["choices"][0]["message"]["role"] == "assistant"


async def test_chat_completions_unknown_model_404() -> None:
    app = await _build_app([AIMessage(content="ok")])
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "does-not-exist",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
    assert resp.status_code == 404


async def test_chat_completions_by_display_name() -> None:
    """Request using the display_name resolves correctly."""
    app = await _build_app([AIMessage(content="Hi")])
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "Mock Topology",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
    assert resp.status_code == 200


async def test_chat_completions_empty_messages_400() -> None:
    app = await _build_app([AIMessage(content="ok")])
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={"model": "mock", "messages": []},
        )
    assert resp.status_code == 400


def _open_webui_hidden_tool_turn() -> list[dict[str, Any]]:
    """The hidden tool turn Open WebUI (v0.13.4+) appends after the latest user turn.

    Open WebUI preloads context (recalled memories, the skills list, attached
    knowledge) as a synthetic tool call: ``hidden_tool_result`` run through
    ``convert_output_to_messages`` yields an assistant turn with null content and
    ``tool_calls``, then its ``role: tool`` result. v0.13.4 changed that content
    from ``""`` to ``null`` (open-webui PR #34265).
    """
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "fc_1",
                    "type": "function",
                    "function": {"name": "recall_memories", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "fc_1", "content": "<memories>...</memories>"},
    ]


async def test_chat_completions_open_webui_hidden_tool_turn_is_dropped() -> None:
    """A null-content assistant tool-call turn must not 500 or reach the model.

    ``dict.get(key, default)`` only defaults a missing key, so the explicit null
    reached ``AIMessage(content=None)`` and failed Pydantic validation as an
    unhandled 500. Golem does not replay client-side tool calls (the ``tool``
    result is already dropped), so the turn is dropped rather than kept as an
    empty assistant message that would trail the user's question.
    """
    mock_client = make_scripted_client([AIMessage(content="Second answer")])
    config = _make_config()
    app = create_app(config=config)
    with patch("golem.api.dependencies.LLMClient", return_value=mock_client):
        await setup_dependencies(app, config=config, probe_factory=_idle_probe_factory())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "mock",
                "messages": [
                    {"role": "user", "content": "First question"},
                    {"role": "assistant", "content": "First answer"},
                    {"role": "user", "content": "Second question"},
                    *_open_webui_hidden_tool_turn(),
                ],
                "stream": False,
            },
        )
    await teardown_dependencies(app)

    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "Second answer"
    sent = mock_client.chat.call_args.args[0]
    assert isinstance(sent[-1], HumanMessage)
    assert sent[-1].content == "Second question"
    assert [m.content for m in sent if isinstance(m, AIMessage)] == ["First answer"]


def test_open_webui_hidden_tool_turn_keeps_continuation_detectable() -> None:
    """A trailing hidden tool turn must not shadow the prior report's marker.

    ``parse_continuation`` reads only the latest assistant turn, so an empty
    assistant message kept for the hidden turn would hide the continuation
    marker and silently start a fresh research run instead of continuing.
    """
    report = f"The findings so far.\n\n---\n\n{CONTINUATION_MARKER} continue?"
    messages = _convert_messages(
        [
            {"role": "user", "content": "original query"},
            {"role": "assistant", "content": report},
            {"role": "user", "content": "continue please"},
            *_open_webui_hidden_tool_turn(),
        ]
    )

    carry = parse_continuation(messages)

    assert carry is not None
    assert "The findings so far." in carry


# ---------------------------------------------------------------------------
# /v1/chat/completions -- streaming
# ---------------------------------------------------------------------------


async def test_chat_completions_streaming_200() -> None:
    app = await _build_app([AIMessage(content="Streaming answer")])
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "mock",
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
            },
        )
    assert resp.status_code == 200


async def test_chat_completions_streaming_content_type() -> None:
    app = await _build_app([AIMessage(content="Hi")])
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "mock",
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
            },
        )
    assert "text/event-stream" in resp.headers["content-type"]


async def test_chat_completions_streaming_has_done_sentinel() -> None:
    app = await _build_app([AIMessage(content="Done")])
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "mock",
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
            },
        )
    assert "[DONE]" in resp.text


async def test_chat_completions_streaming_contains_response_content() -> None:
    app = await _build_app([AIMessage(content="Streaming answer")])
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "mock",
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
            },
        )

    lines = [
        line
        for line in resp.text.splitlines()
        if line.startswith("data:") and "[DONE]" not in line
    ]
    contents = []
    for line in lines:
        payload = json.loads(line.removeprefix("data: "))
        delta = payload["choices"][0]["delta"].get("content", "")
        contents.append(delta)

    assert "Streaming answer" in "".join(contents)


async def test_blocking_response_neutralizes_reasoning_tags() -> None:
    """Blocking mode returns the same neutralized text the stream would carry:
    reasoning tags lose their leading ``<``; other tags are untouched."""
    app = await _build_app([AIMessage(content="<think>hidden</think> visible <b>ok</b>")])
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "mock",
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": False,
            },
        )

    content = resp.json()["choices"][0]["message"]["content"]
    assert content == "&lt;think>hidden&lt;/think> visible <b>ok</b>"


async def test_streaming_with_client_system_sends_single_leading_system() -> None:
    """A client system message (e.g. an Open WebUI system prompt) must not reach
    the backend as a second system message: Qwen's chat template rejects any
    system message not at index 0 with HTTP 400, which silently emptied the
    quick topology's streamed reply. It is merged into Golem's leading prompt.
    """
    mock_client = make_scripted_client([AIMessage(content="Merged answer")])
    config = _make_config()
    app = create_app(config=config)
    with patch("golem.api.dependencies.LLMClient", return_value=mock_client):
        await setup_dependencies(app, config=config, probe_factory=_idle_probe_factory())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "mock",
                "messages": [
                    {"role": "system", "content": "Client says: be brief."},
                    {"role": "user", "content": "Hello"},
                ],
                "stream": True,
            },
        )
    await teardown_dependencies(app)

    sent = mock_client.chat.call_args.args[0]
    roles = [type(m).__name__ for m in sent]
    assert roles == ["SystemMessage", "HumanMessage"]
    assert "Client says: be brief." in sent[0].content
    assert "Merged answer" in resp.text
