"""Tests for golem.tools.external.ExternalTool (gate, health check, config)."""

import httpx
import respx
from pydantic import BaseModel

from golem.agent.research.models import Source
from golem.health.models import HealthReason, HealthState
from golem.status import CollectingStatusEmitter
from golem.tools.base import ToolMetadata
from golem.tools.external import ExternalTool

BASE_URL = "http://svc:8080"
HEALTH_URL = f"{BASE_URL}/healthz"


class _DummyArgs(BaseModel):
    pass


class _DummyTool(ExternalTool[_DummyArgs]):
    """Minimal external tool whose operation returns a fixed sentinel."""

    health_path = "/healthz"

    @property
    def metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name="dummy",
            description="A dummy external tool.",
            args_schema=_DummyArgs,
            tags=frozenset({"research"}),
        )

    async def _execute(self, args: _DummyArgs) -> tuple[str, list[Source]]:
        return "EXECUTED", []


def _emitter() -> CollectingStatusEmitter:
    return CollectingStatusEmitter()


@respx.mock
async def test_health_check_assigns_result() -> None:
    respx.get(HEALTH_URL).mock(return_value=httpx.Response(200))
    tool = _DummyTool(base_url=BASE_URL)
    status = await tool.health_check()
    assert tool.health is status
    assert status.status is HealthState.AVAILABLE


@respx.mock
async def test_not_configured_health_check_makes_no_network_call() -> None:
    tool = _DummyTool(base_url=None)
    status = await tool.health_check()
    assert status.status is HealthState.UNAVAILABLE
    assert status.reason is HealthReason.NOT_CONFIGURED
    assert respx.calls.call_count == 0


@respx.mock
async def test_unknown_health_proceeds_without_probing() -> None:
    health_route = respx.get(HEALTH_URL).mock(return_value=httpx.Response(200))
    tool = _DummyTool(base_url=BASE_URL)  # health starts UNKNOWN
    result = await tool.run({}, _emitter())
    assert result.success
    assert result.data == "EXECUTED"
    assert not health_route.called  # the gate does not probe on UNKNOWN


@respx.mock
async def test_gate_reprobe_recovers_then_proceeds() -> None:
    respx.get(HEALTH_URL).mock(return_value=httpx.Response(200))
    tool = _DummyTool(base_url=BASE_URL)
    tool._mark_unavailable(HealthReason.TIMEOUT)  # cached UNAVAILABLE
    result = await tool.run({}, _emitter())
    assert result.data == "EXECUTED"
    assert tool.health.status is HealthState.AVAILABLE


@respx.mock
async def test_gate_reprobe_still_failing_returns_soft_message() -> None:
    respx.get(HEALTH_URL).mock(side_effect=httpx.ConnectError("refused"))
    tool = _DummyTool(base_url=BASE_URL)
    tool._mark_unavailable(HealthReason.UNREACHABLE)
    result = await tool.run({}, _emitter())
    assert result.success  # soft result is delivered as content, not an error
    assert "dummy is currently unavailable" in result.data
    assert "service unreachable" in result.data


@respx.mock
async def test_not_configured_invoke_returns_message_no_network() -> None:
    tool = _DummyTool(base_url=None)
    result = await tool.run({}, _emitter())
    assert "dummy is currently unavailable" in result.data
    assert "not configured" in result.data
    assert respx.calls.call_count == 0
