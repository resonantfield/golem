"""Tests for golem.tools.external.ExternalTool (gate, health check, concurrency)."""

import asyncio

import httpx
import pytest
import respx
from pydantic import BaseModel

from golem.agent.research.models import Source
from golem.health.models import HealthReason, HealthState
from golem.status import CollectingStatusEmitter
from golem.tools.base import ToolError, ToolMetadata
from golem.tools.external import ExternalTool
from golem.tools.fetch_webpage import FetchWebpageTool
from golem.tools.web_search import WebSearchTool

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


# ----------------------------------------------------------------------
# Outbound concurrency gate
# ----------------------------------------------------------------------


# Upper bound on a call that must return promptly, so a missing gate fails the
# test instead of hanging it. Far above any timeout these tests configure; it is
# a hang guard, never a timing assertion.
_HANG_GUARD_SECONDS: float = 2.0


async def _drain(cycles: int = 50) -> None:
    """Yield to the event loop repeatedly so every runnable task advances.

    Deterministic (each cycle is a bare yield, not a wall-clock wait), so an
    assertion taken afterwards sees every task parked at its next real await.

    Args:
        cycles: How many times to yield control.
    """
    for _ in range(cycles):
        await asyncio.sleep(0)  # noqa: ASYNC110 -- a yield, not a timed wait


class _GatedToolBase(ExternalTool[_DummyArgs]):
    """Scaffold for the gate tests: names itself and starts health UNKNOWN.

    Health starts UNKNOWN, so ``_ensure_available`` proceeds without probing
    and these tests need no network. A short ``acquire_timeout`` keeps a leaked
    permit surfacing as a failed result rather than a hung test.
    """

    health_path = "/healthz"
    acquire_timeout = 5.0
    tool_name = "gated"

    @property
    def metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name=self.tool_name,
            description="A gated external tool.",
            args_schema=_DummyArgs,
            tags=frozenset(),
        )


class _OccupancyTool(_GatedToolBase):
    """Records peak concurrent occupancy of ``_execute``, held until released."""

    max_concurrency = 3
    acquire_timeout = 10.0
    tool_name = "occupancy"

    def __init__(self) -> None:
        super().__init__(base_url=BASE_URL)
        self.occupancy = 0
        self.peak = 0
        self.release = asyncio.Event()

    async def _execute(self, args: _DummyArgs) -> tuple[str, list[Source]]:
        self.occupancy += 1
        self.peak = max(self.peak, self.occupancy)
        await self.release.wait()
        self.occupancy -= 1
        return "EXECUTED", []


class _ImmediateTool(_GatedToolBase):
    """Returns at once; used to prove permits come back between calls."""

    max_concurrency = 2
    tool_name = "immediate"

    def __init__(self) -> None:
        super().__init__(base_url=BASE_URL)
        self.calls = 0

    async def _execute(self, args: _DummyArgs) -> tuple[str, list[Source]]:
        self.calls += 1
        return "EXECUTED", []


class _ToolErrorTool(_GatedToolBase):
    """Raises ``ToolError`` on its first two calls, then succeeds."""

    max_concurrency = 1
    tool_name = "tool_error"
    _FAILING_CALLS = 2

    def __init__(self) -> None:
        super().__init__(base_url=BASE_URL)
        self.calls = 0

    async def _execute(self, args: _DummyArgs) -> tuple[str, list[Source]]:
        self.calls += 1
        if self.calls <= self._FAILING_CALLS:
            raise ToolError("upstream refused")
        return "EXECUTED", []


class _RaisingTool(_GatedToolBase):
    """Raises an unexpected ``ValueError`` until ``raise_next`` is cleared."""

    max_concurrency = 1
    tool_name = "raising"

    def __init__(self) -> None:
        super().__init__(base_url=BASE_URL)
        self.raise_next = True

    async def _execute(self, args: _DummyArgs) -> tuple[str, list[Source]]:
        if self.raise_next:
            raise ValueError("unexpected failure")
        return "EXECUTED", []


class _UnconfiguredTool(_GatedToolBase):
    """Has no base URL, so every call short-circuits in the availability gate."""

    max_concurrency = 2
    tool_name = "unconfigured"

    def __init__(self) -> None:
        super().__init__(base_url=None)

    async def _execute(self, args: _DummyArgs) -> tuple[str, list[Source]]:
        raise AssertionError("_execute must not run when the tool is not configured")


class _HoldingTool(_GatedToolBase):
    """Holds its single permit inside ``_execute`` until released."""

    max_concurrency = 1
    acquire_timeout = 0.05
    tool_name = "holding"

    def __init__(self) -> None:
        super().__init__(base_url=BASE_URL)
        self.release = asyncio.Event()

    async def _execute(self, args: _DummyArgs) -> tuple[str, list[Source]]:
        await self.release.wait()
        return "EXECUTED", []


async def test_gate_bounds_concurrent_execution() -> None:
    """At most ``max_concurrency`` callers occupy ``_execute`` at once."""
    tool = _OccupancyTool()
    tasks = [asyncio.create_task(tool.run({}, _emitter())) for _ in range(10)]
    await _drain()

    assert tool.peak == 3, f"expected peak occupancy 3, saw {tool.peak}"

    tool.release.set()
    results = await asyncio.gather(*tasks)
    assert len(results) == 10
    assert all(result.success for result in results)
    assert tool.peak == 3


async def test_permit_released_on_success() -> None:
    """More sequential calls than the bound all proceed."""
    tool = _ImmediateTool()
    for _ in range(5):
        result = await tool.run({}, _emitter())
        assert result.success
        assert result.data == "EXECUTED"
    assert tool.calls == 5


async def test_permit_released_on_tool_error() -> None:
    """A caught ``ToolError`` still returns the permit."""
    tool = _ToolErrorTool()
    for _ in range(2):
        failed = await tool.run({}, _emitter())
        assert not failed.success
        assert failed.error == "upstream refused"

    recovered = await tool.run({}, _emitter())
    assert recovered.success
    assert recovered.data == "EXECUTED"


async def test_permit_released_on_unexpected_exception() -> None:
    """An exception propagating out of ``execute`` still returns the permit."""
    tool = _RaisingTool()
    with pytest.raises(ValueError, match="unexpected failure"):
        await tool.execute(_DummyArgs(), _emitter())

    tool.raise_next = False
    result = await tool.execute(_DummyArgs(), _emitter())
    assert result.success
    assert result.data == "EXECUTED"


@respx.mock
async def test_permit_released_on_availability_gate_path() -> None:
    """The not-configured early return does not leak its permit."""
    tool = _UnconfiguredTool()
    for _ in range(5):
        result = await tool.run({}, _emitter())
        assert result.success
        assert "not configured" in result.data
    assert respx.calls.call_count == 0


async def test_acquire_timeout_returns_capacity_failure() -> None:
    """A caller that waits out ``acquire_timeout`` fails without taking a permit."""
    tool = _HoldingTool()
    holder = asyncio.create_task(tool.run({}, _emitter()))
    await _drain()

    blocked = await asyncio.wait_for(tool.run({}, _emitter()), _HANG_GUARD_SECONDS)
    assert not blocked.success
    assert "capacity" in (blocked.error or "")

    tool.release.set()
    held = await asyncio.wait_for(holder, _HANG_GUARD_SECONDS)
    assert held.success
    assert held.data == "EXECUTED"


async def test_gates_are_per_subclass() -> None:
    """Saturating one tool does not block a different tool."""
    saturated = _HoldingTool()
    other = _ImmediateTool()
    holder = asyncio.create_task(saturated.run({}, _emitter()))
    await _drain()

    result = await other.run({}, _emitter())
    assert result.success
    assert result.data == "EXECUTED"

    saturated.release.set()
    assert (await holder).success


def test_configured_concurrency_values() -> None:
    """The shipped tools carry their intended caps.

    ``fetch_webpage`` is 3 because Browserless runs CONCURRENT=5, QUEUED=5, and a
    9-worker round at 3 parallel fetches each would demand 27 slots at once.
    """
    assert WebSearchTool().max_concurrency == 3
    assert FetchWebpageTool().max_concurrency == 3
