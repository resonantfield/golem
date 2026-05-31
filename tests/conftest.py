"""Shared pytest fixtures."""

import pytest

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
