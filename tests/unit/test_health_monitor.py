"""Tests for golem.health.monitor.HealthMonitor."""

import asyncio
from datetime import UTC, datetime

import pytest

from golem.health.models import HealthState, HealthStatus
from golem.health.monitor import HealthMonitor


class _FakeComponent:
    """Minimal HealthCheckable for monitor tests."""

    def __init__(self, name: str, state: HealthState, *, raises: bool = False) -> None:
        self.name = name
        self._health = HealthStatus(status=state, checked_at=datetime.now(UTC))
        self._raises = raises
        self.checks = 0

    @property
    def health(self) -> HealthStatus:
        return self._health

    async def health_check(self, timeout: float | None = None) -> HealthStatus:
        self.checks += 1
        if self._raises:
            raise RuntimeError("probe blew up")
        return self._health


def _monitor(backends: list[_FakeComponent], tools: list[_FakeComponent]) -> HealthMonitor:
    return HealthMonitor(backends, tools, interval=0.01, timeout=1.0)


async def test_check_all_probes_every_component() -> None:
    backend = _FakeComponent("qwen-27b", HealthState.AVAILABLE)
    tool = _FakeComponent("web_search", HealthState.AVAILABLE)
    await _monitor([backend], [tool]).check_all()
    assert backend.checks == 1
    assert tool.checks == 1


async def test_check_all_survives_a_raising_probe() -> None:
    bad = _FakeComponent("bad", HealthState.AVAILABLE, raises=True)
    good = _FakeComponent("good", HealthState.AVAILABLE)
    # Must not raise even though one component's probe raises.
    await _monitor([bad], [good]).check_all()
    assert good.checks == 1


async def test_components_maps_name_to_health() -> None:
    backend = _FakeComponent("qwen-27b", HealthState.AVAILABLE)
    tool = _FakeComponent("web_search", HealthState.UNAVAILABLE)
    components = _monitor([backend], [tool]).components()
    assert set(components) == {"qwen-27b", "web_search"}
    assert components["web_search"].status is HealthState.UNAVAILABLE


async def test_backend_and_tool_components_are_grouped() -> None:
    backend = _FakeComponent("qwen-27b", HealthState.AVAILABLE)
    tool = _FakeComponent("web_search", HealthState.UNAVAILABLE)
    monitor = _monitor([backend], [tool])
    assert set(monitor.backend_components()) == {"qwen-27b"}
    assert set(monitor.tool_components()) == {"web_search"}
    assert monitor.backend_components()["qwen-27b"].status is HealthState.AVAILABLE
    assert monitor.tool_components()["web_search"].status is HealthState.UNAVAILABLE


async def test_is_degraded_true_when_backend_unavailable() -> None:
    backend = _FakeComponent("qwen-27b", HealthState.UNAVAILABLE)
    tool = _FakeComponent("web_search", HealthState.AVAILABLE)
    assert _monitor([backend], [tool]).is_degraded() is True


async def test_is_degraded_true_when_backend_unknown() -> None:
    backend = _FakeComponent("qwen-27b", HealthState.UNKNOWN)
    assert _monitor([backend], []).is_degraded() is True


async def test_is_degraded_false_when_only_tool_down() -> None:
    backend = _FakeComponent("qwen-27b", HealthState.AVAILABLE)
    tool = _FakeComponent("web_search", HealthState.UNAVAILABLE)
    assert _monitor([backend], [tool]).is_degraded() is False


async def test_run_periodic_cancels_cleanly() -> None:
    backend = _FakeComponent("qwen-27b", HealthState.AVAILABLE)
    monitor = _monitor([backend], [])
    task = asyncio.create_task(monitor.run_periodic())
    await asyncio.sleep(0)  # let the task start
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
