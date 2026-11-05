"""Backend state-machine tests for HealthMonitor.

Covers the is_available truth table over DEAD/IDLE/BUSY/UNKNOWN plus the explicit
mark-down override, probe_now bypassing the periodic cache, stall tracking, and
is_degraded. The scripted probe lets each test drive the exact BackendHealth the
monitor records without any network.
"""

import io
import logging
import sys
from collections.abc import Iterator

import httpx
import pytest
import structlog

from golem.health.models import HealthReason
from golem.health.monitor import HealthMonitor
from golem.health.probes import BackendHealth, BackendState
from golem.logging_config import configure_logging


@pytest.fixture
def restore_logging() -> Iterator[None]:
    """Save and restore global logging and structlog state around a test."""
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level
    try:
        yield
    finally:
        structlog.contextvars.clear_contextvars()
        root.handlers = saved_handlers
        root.setLevel(saved_level)
        structlog.reset_defaults()


def _health(
    state: BackendState,
    *,
    progressing: bool | None = None,
    gen: float | None = None,
    at: float = 0.0,
) -> BackendHealth:
    return BackendHealth(
        state=state,
        progressing=progressing,
        generation_tokens_total=gen,
        probe_latency_ms=1.0,
        checked_at=at,
    )


class _FakeBackend:
    def __init__(self, name: str = "b") -> None:
        self.name = name
        self.server_type = "test"
        self.health_base_url = "http://fake"


class _ScriptedProbe:
    def __init__(self, samples: list[BackendHealth]) -> None:
        self._samples = samples
        self.calls = 0

    async def probe(
        self, client: httpx.AsyncClient, base_url: str, previous: BackendHealth | None
    ) -> BackendHealth:
        sample = self._samples[min(self.calls, len(self._samples) - 1)]
        self.calls += 1
        return sample


def _monitor(samples: list[BackendHealth]) -> HealthMonitor:
    probe = _ScriptedProbe(samples)
    return HealthMonitor(
        [_FakeBackend()], [], interval=1.0, timeout=1.0, probe_factory=lambda st: probe
    )


# -- is_available truth table ------------------------------------------------


@pytest.mark.parametrize(
    ("state", "available"),
    [
        (BackendState.DEAD, False),
        (BackendState.IDLE, True),
        (BackendState.BUSY, True),
        (BackendState.UNKNOWN, True),  # behavior change: UNKNOWN now reads available
    ],
)
async def test_is_available_over_states(state: BackendState, available: bool) -> None:
    monitor = _monitor([_health(state)])
    await monitor.check_all()
    assert monitor.is_available("b") is available


async def test_unprobed_backend_is_unavailable() -> None:
    monitor = _monitor([_health(BackendState.IDLE)])
    # No check_all yet: nothing probed.
    assert monitor.is_available("b") is False


async def test_mark_down_override_beats_a_live_state() -> None:
    monitor = _monitor([_health(BackendState.IDLE)])
    await monitor.check_all()
    assert monitor.is_available("b") is True
    monitor.mark_unavailable("b", HealthReason.UNREACHABLE)
    assert monitor.is_available("b") is False  # override wins over IDLE


async def test_override_cleared_by_a_later_successful_probe() -> None:
    monitor = _monitor([_health(BackendState.IDLE), _health(BackendState.IDLE)])
    await monitor.check_all()
    monitor.mark_unavailable("b")
    assert monitor.is_available("b") is False
    await monitor.check_all()  # a successful (non-DEAD) probe restores it
    assert monitor.is_available("b") is True


async def test_override_survives_a_dead_probe() -> None:
    monitor = _monitor([_health(BackendState.IDLE), _health(BackendState.DEAD)])
    await monitor.check_all()
    monitor.mark_unavailable("b")
    await monitor.check_all()  # DEAD does not clear the override
    assert monitor.is_available("b") is False


# -- probe_now ---------------------------------------------------------------


async def test_probe_now_bypasses_the_cache() -> None:
    monitor = _monitor([_health(BackendState.IDLE), _health(BackendState.BUSY)])
    await monitor.check_all()  # caches IDLE
    assert monitor.backend_health("b") is not None
    fresh = await monitor.probe_now("b")  # forces a new sample
    assert fresh.state is BackendState.BUSY
    assert monitor.backend_health("b").state is BackendState.BUSY


async def test_probe_now_unknown_backend_raises() -> None:
    monitor = _monitor([_health(BackendState.IDLE)])
    with pytest.raises(KeyError):
        await monitor.probe_now("missing")


# -- stall tracking ----------------------------------------------------------


async def _run_samples(samples: list[BackendHealth]) -> list[bool]:
    """Feed ``samples`` through a monitor and return is_stalled after each one."""
    monitor = _monitor(samples)
    flags: list[bool] = []
    for _ in samples:
        await monitor.check_all()
        flags.append(monitor.is_stalled("b"))
    return flags


def _busy(at: float, *, progressing: bool | None) -> BackendHealth:
    return _health(BackendState.BUSY, progressing=progressing, at=at)


async def test_stall_is_sixty_seconds_without_progress_at_a_ten_second_interval() -> None:
    samples = [_busy(0.0, progressing=True)]
    samples += [_busy(t, progressing=False) for t in (10.0, 20.0, 30.0, 40.0, 50.0, 60.0)]
    flags = await _run_samples(samples)
    assert flags == [False, False, False, False, False, False, True]


async def test_two_non_progressing_samples_at_a_fast_interval_are_not_a_stall() -> None:
    # The old two-sample rule flagged this after 20 seconds; time-based does not.
    flags = await _run_samples(
        [
            _busy(0.0, progressing=True),
            _busy(10.0, progressing=False),
            _busy(20.0, progressing=False),
        ]
    )
    assert flags == [False, False, False]


async def test_stall_matches_the_old_rule_at_a_thirty_second_interval() -> None:
    flags = await _run_samples(
        [
            _busy(0.0, progressing=True),
            _busy(30.0, progressing=False),
            _busy(60.0, progressing=False),
        ]
    )
    assert flags == [False, False, True]


async def test_unknown_progress_holds_the_stall_window() -> None:
    # progressing None neither restarts nor clears the window.
    flags = await _run_samples(
        [
            _busy(0.0, progressing=True),
            _busy(30.0, progressing=False),
            _busy(45.0, progressing=None),
            _busy(60.0, progressing=False),
        ]
    )
    assert flags == [False, False, False, True]


async def test_stall_resets_on_progress() -> None:
    flags = await _run_samples(
        [
            _busy(0.0, progressing=True),
            _busy(60.0, progressing=False),
            _busy(70.0, progressing=True),
            _busy(80.0, progressing=False),
        ]
    )
    assert flags == [False, True, False, False]


async def test_stall_resets_when_no_longer_busy() -> None:
    flags = await _run_samples(
        [
            _busy(0.0, progressing=True),
            _busy(60.0, progressing=False),
            _health(BackendState.IDLE, at=70.0),
            _busy(80.0, progressing=False),
        ]
    )
    assert flags == [False, True, False, False]


# -- is_degraded -------------------------------------------------------------


@pytest.mark.parametrize(
    ("state", "degraded"),
    [
        (BackendState.DEAD, True),
        (BackendState.IDLE, False),
        (BackendState.BUSY, False),
        (BackendState.UNKNOWN, False),
    ],
)
async def test_is_degraded_over_states(state: BackendState, degraded: bool) -> None:
    monitor = _monitor([_health(state)])
    await monitor.check_all()
    assert monitor.is_degraded() is degraded


async def test_is_degraded_true_under_override() -> None:
    monitor = _monitor([_health(BackendState.IDLE)])
    await monitor.check_all()
    monitor.mark_unavailable("b")
    assert monitor.is_degraded() is True


async def test_transition_log_renders_backend_and_states(
    restore_logging: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Defect 2 regression (2026-07-28): the transition line rendered through the
    real formatter chain must contain the backend name and both state values.
    Fails on current code, where stdlib ``extra=`` fields are dropped because the
    foreign_pre_chain lacks structlog.stdlib.ExtraAdder.
    """
    buffer = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buffer)
    configure_logging("INFO", log_format="json")

    monitor = _monitor([_health(BackendState.IDLE), _health(BackendState.BUSY)])
    await monitor.check_all()  # None -> IDLE (transition)
    await monitor.check_all()  # IDLE -> BUSY (transition)

    output = buffer.getvalue()
    assert "backend health transition" in output
    assert '"backend"' in output  # the backend name field renders
    assert '"b"' in output  # the backend name value
    assert "idle" in output  # the previous/new state value
    assert "busy" in output  # the new state value


async def test_transition_logs_only_on_state_change(caplog: pytest.LogCaptureFixture) -> None:
    monitor = _monitor(
        [_health(BackendState.IDLE), _health(BackendState.IDLE), _health(BackendState.BUSY)]
    )
    with caplog.at_level("INFO", logger="golem.health.monitor"):
        await monitor.check_all()  # None -> IDLE (first sample)
        await monitor.check_all()  # IDLE -> IDLE (no transition)
        await monitor.check_all()  # IDLE -> BUSY (transition)
    transitions = [r for r in caplog.records if "transition" in r.getMessage()]
    assert len(transitions) == 2  # never per-probe; only on a state change


async def test_backend_rows_bundle_health_and_flags() -> None:
    monitor = _monitor(
        [
            _health(BackendState.BUSY, progressing=True, at=0.0),
            _health(BackendState.BUSY, progressing=False, at=60.0),
        ]
    )
    await monitor.check_all()
    await monitor.check_all()  # sixty seconds without progress -> stalled
    rows = monitor.backend_rows()
    assert set(rows) == {"b"}
    assert rows["b"].health.state is BackendState.BUSY
    assert rows["b"].stalled is True
    assert rows["b"].marked_down is False
