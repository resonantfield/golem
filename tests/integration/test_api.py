"""Integration tests: FastAPI app with a mock LLM backend.

Uses httpx.AsyncClient in ASGI mode to send real HTTP requests to the
app without starting a server process.

Note: ASGITransport does not trigger the ASGI lifespan, so we manually
call setup_dependencies to populate app.state before issuing requests.
"""

import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any
from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient
from langchain_core.messages import AIMessage

from golem.api.app import create_app
from golem.api.dependencies import setup_dependencies, teardown_dependencies
from golem.config import BackendConfig, GolemConfig, TopologyConfig, TopologyLimits
from golem.health.models import HealthState, HealthStatus
from golem.health.monitor import HealthMonitor
from tests.conftest import make_scripted_client


def _make_config() -> GolemConfig:
    backend = BackendConfig(
        url="http://mock/v1",
        model_name="mock-model",
        capabilities=frozenset({"text"}),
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
        await setup_dependencies(app, config=config)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client

    await teardown_dependencies(app)


async def _build_app(responses: list[AIMessage]) -> Any:  # noqa: ANN401
    """Build an app with a scripted mock client and populate its state."""
    config = _make_config()
    mock_client = make_scripted_client(responses)
    app = create_app(config=config)
    with patch("golem.api.dependencies.LLMClient", return_value=mock_client):
        await setup_dependencies(app, config=config)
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


def _app_with_monitor(
    backends: list[_FakeComponent],
    tools: list[_FakeComponent],
) -> Any:  # noqa: ANN401
    """Build an app whose /health monitor is in a fixed, fake state.

    Sets ``app.state.health_monitor`` directly (ASGITransport does not run the
    lifespan), so /health reports the given backend and tool health
    deterministically without real probes.
    """
    app = create_app(config=_make_config())
    app.state.health_monitor = HealthMonitor(backends, tools, interval=30.0, timeout=5.0)
    return app


# ---------------------------------------------------------------------------
# GET / (status page)
# ---------------------------------------------------------------------------


async def test_status_page_returns_html(app_client: AsyncClient) -> None:
    resp = await app_client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Golem" in resp.text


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
    app = _app_with_monitor(
        [_FakeComponent("qwen-27b", HealthState.AVAILABLE)],
        [_FakeComponent("web_search", HealthState.UNAVAILABLE)],
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["components"]["web_search"]["status"] == "unavailable"


async def test_health_endpoint_down_backend_is_degraded() -> None:
    app = _app_with_monitor(
        [_FakeComponent("qwen-27b", HealthState.UNAVAILABLE)],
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
