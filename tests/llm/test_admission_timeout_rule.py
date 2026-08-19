"""Tests for the admission layer's server-type-aware timeout classification.

On a call timeout the admission layer probes the backend fresh and only marks it
down when it is DEAD or BUSY-and-stalled; a BUSY backend that is still generating
(or whose progress is unknown), and an IDLE or UNKNOWN backend, are left
available. A connect-class transport error still marks down unconditionally.

The harness raises the chosen error on every call with ``max_call_retries=1``, so
one attempt drives the classification and then :class:`BackendsExhaustedError`,
letting each test assert the mark-down decision the classification made.
"""

import asyncio

import httpx
import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from golem.config import BackendConfig
from golem.exceptions import BackendsExhaustedError, LLMTimeoutError
from golem.health.models import HealthReason
from golem.health.probes import BackendHealth, BackendState
from golem.llm.admission import AdmissionRouter
from golem.llm.models import TokenUsage
from golem.llm.router import ModelRouter


def _bh(state: BackendState, *, progressing: bool | None = None) -> BackendHealth:
    return BackendHealth(
        state=state, progressing=progressing, probe_latency_ms=1.0, checked_at=0.0
    )


def _config() -> BackendConfig:
    return BackendConfig(
        url="http://localhost:9999/v1",
        model_name="fake",
        capabilities=frozenset({"text"}),
        slots=1,
        server_type="llama-server",
    )


class _RaisingClient:
    """A client whose chat always raises the configured error."""

    def __init__(self, name: str, error: Exception) -> None:
        self.name = name
        self._error = error
        self.calls = 0

    async def chat(
        self,
        messages: list[BaseMessage],
        tools: object = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        structured_output: object = None,
    ) -> tuple[AIMessage, TokenUsage]:
        self.calls += 1
        raise self._error


class _ProbeMonitor:
    """A monitor stand-in with a scripted probe_now result and stall flag."""

    def __init__(self, name: str, probe_result: BackendHealth, *, stalled: bool = False) -> None:
        self._name = name
        self._probe_result = probe_result
        self._stalled = stalled
        self._down: set[str] = set()
        self.marked: list[tuple[str, HealthReason]] = []

    def is_available(self, name: str) -> bool:
        return name == self._name and name not in self._down

    def mark_unavailable(self, name: str, reason: HealthReason = HealthReason.UNREACHABLE) -> None:
        self.marked.append((name, reason))
        self._down.add(name)

    def is_stalled(self, name: str) -> bool:
        return self._stalled

    async def probe_now(self, name: str) -> BackendHealth:
        return self._probe_result


def _build(
    error: Exception,
    probe_result: BackendHealth,
    *,
    stalled: bool = False,
) -> tuple[AdmissionRouter, _ProbeMonitor]:
    client = _RaisingClient("A", error)
    router = ModelRouter(clients={"A": client}, configs={"A": _config()})  # type: ignore[dict-item]
    monitor = _ProbeMonitor("A", probe_result, stalled=stalled)
    admission = AdmissionRouter(
        router,  # type: ignore[arg-type]
        monitor,  # type: ignore[arg-type]
        {"supervisor": ["A"], "worker": ["A"]},
        max_call_retries=1,
    )
    return admission, monitor


def _dl() -> float:
    return asyncio.get_running_loop().time() + 10.0


def _q() -> list[BaseMessage]:
    return [HumanMessage(content="q")]


async def _run(admission: AdmissionRouter) -> None:
    with pytest.raises(BackendsExhaustedError):
        await admission.chat("supervisor", _q(), deadline=_dl())


# -- timeout branches --------------------------------------------------------


async def test_timeout_dead_marks_down(caplog: pytest.LogCaptureFixture) -> None:
    admission, monitor = _build(LLMTimeoutError("slow", backend_name="A"), _bh(BackendState.DEAD))
    with caplog.at_level("WARNING", logger="golem.llm.admission"):
        await _run(admission)
    assert [name for name, _ in monitor.marked] == ["A"]
    record = next(r for r in caplog.records if "dead after call timeout" in r.getMessage())
    # The classification line carries backend name and the fresh probe's state.
    assert record.backend == "A"
    assert record.state == "dead"


async def test_timeout_busy_stalled_marks_down(caplog: pytest.LogCaptureFixture) -> None:
    admission, monitor = _build(
        LLMTimeoutError("slow", backend_name="A"),
        _bh(BackendState.BUSY, progressing=False),
        stalled=True,
    )
    with caplog.at_level("WARNING", logger="golem.llm.admission"):
        await _run(admission)
    assert [name for name, _ in monitor.marked] == ["A"]
    assert any("stalled" in r.getMessage() for r in caplog.records)


async def test_timeout_busy_progressing_not_marked(caplog: pytest.LogCaptureFixture) -> None:
    admission, monitor = _build(
        LLMTimeoutError("slow", backend_name="A"),
        _bh(BackendState.BUSY, progressing=True),
        stalled=False,
    )
    with caplog.at_level("WARNING", logger="golem.llm.admission"):
        await _run(admission)
    assert monitor.marked == []  # left available while generating
    assert any("backend remains available" in r.getMessage() for r in caplog.records)


async def test_timeout_busy_progress_unknown_not_marked() -> None:
    admission, monitor = _build(
        LLMTimeoutError("slow", backend_name="A"),
        _bh(BackendState.BUSY, progressing=None),
        stalled=False,
    )
    await _run(admission)
    assert monitor.marked == []  # progressing None is not a stall


async def test_timeout_idle_not_marked() -> None:
    admission, monitor = _build(LLMTimeoutError("slow", backend_name="A"), _bh(BackendState.IDLE))
    await _run(admission)
    assert monitor.marked == []


async def test_timeout_unknown_not_marked() -> None:
    admission, monitor = _build(
        LLMTimeoutError("slow", backend_name="A"), _bh(BackendState.UNKNOWN)
    )
    await _run(admission)
    assert monitor.marked == []


# -- connect-class branch (unchanged) ----------------------------------------


async def test_connect_error_marks_down_unreachable(caplog: pytest.LogCaptureFixture) -> None:
    admission, monitor = _build(httpx.ConnectError("connection refused"), _bh(BackendState.IDLE))
    with caplog.at_level("WARNING", logger="golem.llm.admission"):
        await _run(admission)
    assert monitor.marked == [("A", HealthReason.UNREACHABLE)]
    assert any("marked unavailable" in r.getMessage() for r in caplog.records)
