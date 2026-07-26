"""Shared pytest fixtures."""

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage

from golem.config import BackendConfig, GolemConfig, TopologyConfig, TopologyLimits
from golem.health.models import HealthState, HealthStatus
from golem.llm.models import TokenUsage
from golem.status import CollectingStatusEmitter
from golem.tools.calculator import CalculatorTool
from golem.tools.datetime_tool import DatetimeTool
from golem.tools.registry import ToolRegistry


@pytest.fixture
def collecting_emitter() -> CollectingStatusEmitter:
    """A StatusEmitter that collects events in a list for assertions."""
    return CollectingStatusEmitter(
        agent_name="test-agent",
        agent_role="test",
        correlation_id="test-correlation-id",
    )


@pytest.fixture
def test_registry() -> ToolRegistry:
    """A ToolRegistry pre-loaded with the built-in datetime and calculator tools."""
    registry = ToolRegistry()
    registry.register(DatetimeTool())
    registry.register(CalculatorTool())
    return registry


def _make_mock_client(responses: list[AIMessage]) -> MagicMock:
    """Build a mock LLMClient that returns scripted AIMessage responses in sequence.

    The mock satisfies the ``HealthCheckable`` shape the monitor expects: it
    exposes ``name`` and an AVAILABLE ``health`` snapshot, and ``health_check``
    returns a HealthStatus.
    """
    token_usage = TokenUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30)
    healthy = HealthStatus(
        status=HealthState.AVAILABLE,
        checked_at=datetime.now(UTC),
        latency_ms=1.0,
    )
    client = MagicMock()
    client.name = "mock-backend"
    client.backend_name = "mock-backend"
    client.health = healthy
    client.chat = AsyncMock(side_effect=[(msg, token_usage) for msg in responses])
    client.health_check = AsyncMock(return_value=healthy)
    client.close = AsyncMock()
    return client


@pytest.fixture
def mock_llm_client() -> MagicMock:
    """A mock LLMClient that returns a single plain text response."""
    return _make_mock_client([AIMessage(content="Mock response")])


@pytest.fixture
def test_config(tmp_path: Path) -> GolemConfig:
    """A GolemConfig with a mock backend and a single react topology."""
    backend = BackendConfig(
        url="http://localhost:9999/v1",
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


def make_scripted_client(responses: list[AIMessage]) -> MagicMock:
    """Build a mock LLMClient with a custom response sequence.

    Exported as a function (not fixture) so integration tests can call it
    directly with their own response lists.
    """
    return _make_mock_client(responses)
