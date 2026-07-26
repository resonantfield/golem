"""Tests for golem.health.monitor.HealthMonitor (probing, tools, lifecycle).

Backend state-machine behavior (is_available truth table, stall tracking,
probe_now, mark-down override) lives in tests/health/test_monitor_states.py.
This file covers the probing mechanics, the tool path, the derived /health view,
and the periodic loop.
"""

import asyncio
from datetime import UTC, datetime

import httpx
import pytest

from golem.health.models import HealthReason, HealthState, HealthStatus
from golem.health.monitor import HealthMonitor
from golem.health.probes import BackendHealth, BackendState


def _health(state: BackendState) -> BackendHealth:
    return BackendHealth(state=state, probe_latency_ms=1.0, checked_at=0.0)


class _FakeBackend:
    """Minimal ProbeableBackend for monitor tests."""

    def __init__(self, name: str, server_type: str = "llama-server") -> None:
        self.name = name
        self.server_type = server_type
        self.health_base_url = "http://fake"


class _ScriptedProbe:
    """A probe strategy returning a scripted sequence of samples."""

    def __init__(self, samples: list[BackendHealth]) -> None:
        self._samples = samples
        self.calls = 0

    async def probe(
        self, client: httpx.AsyncClient, base_url: str, previous: BackendHealth | None
    ) -> BackendHealth:
        sample = self._samples[min(self.calls, len(self._samples) - 1)]
        self.calls += 1
        return sample


class _RaisingProbe:
    async def probe(
        self, client: httpx.AsyncClient, base_url: str, previous: BackendHealth | None
    ) -> BackendHealth:
        raise RuntimeError("probe blew up")


class _FakeTool:
    """Minimal HealthCheckable tool for monitor tests."""

    def __init__(self, name: str, state: HealthState) -> None:
        self.name = name
        self._health = HealthStatus(status=state, checked_at=datetime.now(UTC))
        self.checks = 0
        self._raises = False

    @property
    def health(self) -> HealthStatus:
        return self._health

    async def health_check(self, timeout: float | None = None) -> HealthStatus:
        self.checks += 1
        if self._raises:
            raise RuntimeError("tool probe blew up")
        return self._health


def _monitor(
    backend_samples: dict[str, list[BackendHealth]],
    tools: list[_FakeTool],
) -> tuple[HealthMonitor, dict[str, _ScriptedProbe]]:
    backends = [_FakeBackend(name, server_type=name) for name in backend_samples]
    probes = {name: _ScriptedProbe(samples) for name, samples in backend_samples.items()}
    monitor = HealthMonitor(
        backends,
        tools,
        interval=0.01,
        timeout=1.0,
        probe_factory=lambda server_type: probes[server_type],
    )
    return monitor, probes


async def test_check_all_probes_backends_and_tools() -> None:
    tool = _FakeTool("web_search", HealthState.AVAILABLE)
    monitor, probes = _monitor({"qwen-27b": [_health(BackendState.IDLE)]}, [tool])
    await monitor.check_all()
    assert probes["qwen-27b"].calls == 1
    assert tool.checks == 1


async def test_check_all_survives_a_raising_probe() -> None:
    tool = _FakeTool("web_search", HealthState.AVAILABLE)
    backends = [_FakeBackend("bad", server_type="bad")]
    monitor = HealthMonitor(
        backends, [tool], interval=0.01, timeout=1.0, probe_factory=lambda st: _RaisingProbe()
    )
    # Must not raise even though the backend's probe raises.
    await monitor.check_all()
    assert tool.checks == 1


async def test_components_maps_backend_and_tool_health() -> None:
    tool = _FakeTool("web_search", HealthState.UNAVAILABLE)
    monitor, _ = _monitor({"qwen-27b": [_health(BackendState.IDLE)]}, [tool])
    await monitor.check_all()
    components = monitor.components()
    assert set(components) == {"qwen-27b", "web_search"}
    # A live IDLE backend surfaces as AVAILABLE in the derived /health view.
    assert components["qwen-27b"].status is HealthState.AVAILABLE
    assert components["web_search"].status is HealthState.UNAVAILABLE


async def test_backend_and_tool_components_are_grouped() -> None:
    tool = _FakeTool("web_search", HealthState.UNAVAILABLE)
    monitor, _ = _monitor({"qwen-27b": [_health(BackendState.IDLE)]}, [tool])
    await monitor.check_all()
    assert set(monitor.backend_components()) == {"qwen-27b"}
    assert set(monitor.tool_components()) == {"web_search"}
    assert monitor.backend_components()["qwen-27b"].status is HealthState.AVAILABLE
    assert monitor.tool_components()["web_search"].status is HealthState.UNAVAILABLE


async def test_dead_backend_surfaces_unavailable_in_components() -> None:
    monitor, _ = _monitor({"qwen-27b": [_health(BackendState.DEAD)]}, [])
    await monitor.check_all()
    status = monitor.backend_components()["qwen-27b"]
    assert status.status is HealthState.UNAVAILABLE
    assert status.reason is HealthReason.UNREACHABLE


async def test_is_degraded_false_when_only_tool_down() -> None:
    tool = _FakeTool("web_search", HealthState.UNAVAILABLE)
    monitor, _ = _monitor({"qwen-27b": [_health(BackendState.IDLE)]}, [tool])
    await monitor.check_all()
    assert monitor.is_degraded() is False


async def test_mark_unavailable_unknown_component_is_ignored() -> None:
    monitor, _ = _monitor({"qwen-27b": [_health(BackendState.IDLE)]}, [])
    await monitor.check_all()
    monitor.mark_unavailable("no-such-backend")  # must not raise
    assert monitor.is_available("qwen-27b") is True


async def test_run_periodic_cancels_cleanly() -> None:
    monitor, _ = _monitor({"qwen-27b": [_health(BackendState.IDLE)]}, [])
    task = asyncio.create_task(monitor.run_periodic())
    await asyncio.sleep(0)  # let the task start
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
