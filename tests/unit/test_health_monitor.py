"""Tests for golem.health.monitor.HealthMonitor."""

import asyncio
from datetime import UTC, datetime

import pytest

from golem.health.models import HealthReason, HealthState, HealthStatus
from golem.health.monitor import HealthMonitor


class _FakeComponent:
    """Minimal HealthCheckable for monitor tests."""

    def __init__(
        self,
        name: str,
        state: HealthState,
        *,
        raises: bool = False,
        recover_to: HealthStatus | None = None,
    ) -> None:
        self.name = name
        self._health = HealthStatus(status=state, checked_at=datetime.now(UTC))
        self._raises = raises
        self._recover_to = recover_to
        self.checks = 0

    @property
    def health(self) -> HealthStatus:
        return self._health

    async def health_check(self, timeout: float | None = None) -> HealthStatus:
        self.checks += 1
        if self._raises:
            raise RuntimeError("probe blew up")
        if self._recover_to is not None:
            self._health = self._recover_to
        return self._health

    def mark_unavailable(self, reason: HealthReason = HealthReason.UNREACHABLE) -> None:
        self._health = HealthStatus(
            status=HealthState.UNAVAILABLE,
            reason=reason,
            checked_at=datetime.now(UTC),
        )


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


async def test_is_available_reflects_component_health() -> None:
    up = _FakeComponent("up", HealthState.AVAILABLE)
    down = _FakeComponent("down", HealthState.UNAVAILABLE)
    unknown = _FakeComponent("unknown", HealthState.UNKNOWN)
    monitor = HealthMonitor([up, down, unknown], [], interval=1.0, timeout=1.0)
    assert monitor.is_available("up") is True
    assert monitor.is_available("down") is False
    assert monitor.is_available("unknown") is False
    assert monitor.is_available("missing") is False  # unknown name


async def test_mark_unavailable_invalidates_health() -> None:
    backend = _FakeComponent("qwen-27b", HealthState.AVAILABLE)
    monitor = HealthMonitor([backend], [], interval=1.0, timeout=1.0)
    assert monitor.is_available("qwen-27b") is True
    monitor.mark_unavailable("qwen-27b", HealthReason.UNREACHABLE)
    assert monitor.is_available("qwen-27b") is False
    assert backend.health.reason is HealthReason.UNREACHABLE


async def test_mark_unavailable_unknown_component_is_ignored() -> None:
    backend = _FakeComponent("qwen-27b", HealthState.AVAILABLE)
    monitor = HealthMonitor([backend], [], interval=1.0, timeout=1.0)
    monitor.mark_unavailable("no-such-backend")  # must not raise
    assert monitor.is_available("qwen-27b") is True


async def test_periodic_probe_restores_a_marked_down_backend() -> None:
    recovered = HealthStatus(
        status=HealthState.AVAILABLE,
        checked_at=datetime.now(UTC),
        latency_ms=1.0,
    )
    backend = _FakeComponent("qwen-27b", HealthState.AVAILABLE, recover_to=recovered)
    monitor = HealthMonitor([backend], [], interval=1.0, timeout=1.0)
    monitor.mark_unavailable("qwen-27b")
    assert monitor.is_available("qwen-27b") is False
    # The probe the periodic loop runs restores the backend once it answers.
    await monitor.check_all()
    assert monitor.is_available("qwen-27b") is True


async def test_run_periodic_cancels_cleanly() -> None:
    backend = _FakeComponent("qwen-27b", HealthState.AVAILABLE)
    monitor = _monitor([backend], [])
    task = asyncio.create_task(monitor.run_periodic())
    await asyncio.sleep(0)  # let the task start
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
