"""Tests for the ``admission.chat`` span and its events."""

import asyncio
from collections.abc import Iterator

import httpx
import pytest
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes
from opentelemetry.trace import StatusCode

from golem.exceptions import (
    BackendsExhaustedError,
    DeadlineExceededError,
    LLMStallError,
    LLMTimeoutError,
)
from golem.health.probes import BackendHealth, BackendState
from tests.tracing.support import MemoryTracing, attrs, events, parent_name
from tests.unit.test_admission import _build, _dl, _q

ROLES = {"supervisor": ["sup"], "worker": ["w1", "w2"]}
SLOTS = {"sup": 1, "w1": 1, "w2": 1}


@pytest.fixture
def mem() -> Iterator[MemoryTracing]:
    """An in-memory tracing runtime."""
    memory = MemoryTracing()
    yield memory
    memory.close()


def _probe(state: BackendState) -> BackendHealth:
    return BackendHealth(state=state, probe_latency_ms=1.0, checked_at=0.0)


async def test_untraced_call_opens_no_span(mem: MemoryTracing) -> None:
    admission, _, _ = _build(SLOTS, ROLES)
    await admission.chat("worker", _q(), deadline=_dl())
    assert mem.spans() == []


async def test_plain_call_attributes_and_slot_event(mem: MemoryTracing) -> None:
    admission, _, _ = _build(SLOTS, ROLES)
    with mem.request():
        await admission.chat("worker", _q(), deadline=_dl())
    spans = mem.spans()
    span = mem.one("admission.chat")
    got = attrs(span)
    assert parent_name(span, spans) == "golem.request"
    assert got[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.CHAIN.value
    assert got["golem.role"] == "worker"
    assert got["golem.admission.deadline_exempt"] is False
    assert got["golem.admission.thinking"] == "default"
    assert got["golem.admission.candidates"] == ("w1", "w2")
    assert got["golem.admission.worker_floor"] is False
    assert got["golem.admission.attempts"] == 1
    assert got["golem.admission.slot_wait_ms"] >= 0
    assert got["golem.backend.name"] == "w1"
    acquired = events(span, "slot_acquired")
    assert len(acquired) == 1
    assert acquired[0]["backend"] == "w1"
    assert acquired[0]["attempt"] == 1
    assert acquired[0]["wait_ms"] >= 0
    assert span.status.status_code is not StatusCode.ERROR


async def test_supervisor_call_deadline_exempt_and_thinking_off(mem: MemoryTracing) -> None:
    admission, _, _ = _build(SLOTS, ROLES)
    with mem.request():
        await admission.chat("supervisor", _q(), deadline=None, thinking=False)
    got = attrs(mem.one("admission.chat"))
    assert got["golem.role"] == "supervisor"
    assert got["golem.admission.deadline_exempt"] is True
    assert got["golem.admission.thinking"] == "off"
    assert got["golem.admission.candidates"] == ("sup",)
    assert got["golem.admission.worker_floor"] is False
    assert got["golem.backend.name"] == "sup"


async def test_slot_wait_is_measured(mem: MemoryTracing) -> None:
    admission, clients, _ = _build({"sup": 1}, {"supervisor": ["sup"], "worker": ["sup"]})
    clients["sup"].gate = asyncio.Event()
    with mem.request():
        first = asyncio.create_task(admission.chat("supervisor", _q(), deadline=_dl()))
        second = asyncio.create_task(admission.chat("supervisor", _q(), deadline=_dl()))
        await asyncio.sleep(0.05)
        clients["sup"].gate.set()
        await asyncio.gather(first, second)
    waits = sorted(attrs(s)["golem.admission.slot_wait_ms"] for s in mem.by_name("admission.chat"))
    assert waits[0] < 40
    assert waits[1] >= 40


async def test_failover_marks_down_and_counts_attempts(mem: MemoryTracing) -> None:
    admission, clients, _ = _build(SLOTS, ROLES)
    clients["w1"].error = httpx.ConnectError("refused")
    with mem.request():
        message, _ = await admission.chat("worker", _q(), deadline=_dl())
    assert message.content == "ok:w2"
    span = mem.one("admission.chat")
    got = attrs(span)
    assert got["golem.admission.attempts"] == 2
    assert got["golem.backend.name"] == "w2"
    assert [e["backend"] for e in events(span, "slot_acquired")] == ["w1", "w2"]
    assert events(span, "failover") == [
        {"backend": "w1", "attempt": 1, "error_type": "ConnectError"}
    ]
    assert events(span, "backend_marked_down") == [{"backend": "w1", "reason": "unreachable"}]
    assert events(span, "exhausted") == []
    assert span.status.status_code is not StatusCode.ERROR


async def test_exhausted(mem: MemoryTracing) -> None:
    admission, clients, _ = _build(SLOTS, ROLES)
    clients["w1"].error = httpx.ConnectError("refused")
    clients["w2"].error = httpx.ConnectError("refused")
    with mem.request(), pytest.raises(BackendsExhaustedError):
        await admission.chat("worker", _q(), deadline=_dl())
    span = mem.one("admission.chat")
    assert span.status.status_code is StatusCode.ERROR
    assert attrs(span)["golem.admission.attempts"] == 2
    assert events(span, "exhausted") == [
        {"attempts": 2, "last_backend": "w2", "error_type": "ConnectError"}
    ]
    assert len(events(span, "backend_marked_down")) == 2


async def test_worker_floor_flag(mem: MemoryTracing) -> None:
    admission, _, monitor = _build(SLOTS, ROLES)
    monitor.mark_unavailable("w1")
    monitor.mark_unavailable("w2")
    with mem.request():
        message, _ = await admission.chat("worker", _q(), deadline=_dl())
    assert message.content == "ok:sup"
    got = attrs(mem.one("admission.chat"))
    assert got["golem.admission.worker_floor"] is True
    assert got["golem.admission.candidates"] == ("sup",)
    assert got["golem.backend.name"] == "sup"


async def test_deadline_exceeded_is_recorded(mem: MemoryTracing) -> None:
    admission, clients, _ = _build({"sup": 1}, {"supervisor": ["sup"], "worker": ["sup"]})
    clients["sup"].gate = asyncio.Event()
    with mem.request():
        holder = asyncio.create_task(admission.chat("supervisor", _q(), deadline=_dl()))
        await asyncio.sleep(0)
        with pytest.raises(DeadlineExceededError):
            await admission.chat("supervisor", _q(), deadline=_dl(0.02))
        clients["sup"].gate.set()
        await holder
    failed = [s for s in mem.by_name("admission.chat") if s.status.status_code is StatusCode.ERROR]
    assert len(failed) == 1
    assert "golem.admission.attempts" not in attrs(failed[0]) or (
        attrs(failed[0])["golem.admission.attempts"] == 0
    )
    assert [e.name for e in failed[0].events] == ["exception"]


@pytest.mark.parametrize(
    ("state", "stalled_flag", "error", "outcome", "marked"),
    [
        (BackendState.DEAD, False, "timeout", "dead", "unreachable"),
        (BackendState.BUSY, True, "timeout", "stalled", "timeout"),
        (BackendState.BUSY, False, "stall", "stall_contradiction", None),
        (BackendState.BUSY, False, "timeout", "generating", None),
        (BackendState.IDLE, False, "timeout", "not_busy", None),
    ],
)
async def test_timeout_classification_events(
    mem: MemoryTracing,
    state: BackendState,
    stalled_flag: bool,
    error: str,
    outcome: str,
    marked: str | None,
) -> None:
    admission, clients, monitor = _build(
        {"sup": 1}, {"supervisor": ["sup"], "worker": ["sup"]}, max_call_retries=1
    )
    clients["sup"].error = (
        LLMStallError(
            "silent",
            backend_name="sup",
            seconds_since_last_event=1.0,
            events_received=0,
            chars_aggregated=0,
        )
        if error == "stall"
        else LLMTimeoutError("timed out", backend_name="sup")
    )
    monitor.probe_results["sup"] = _probe(state)
    if stalled_flag:
        monitor._stalled.add("sup")
    with mem.request(), pytest.raises(BackendsExhaustedError):
        await admission.chat("supervisor", _q(), deadline=_dl())
    span = mem.one("admission.chat")
    assert events(span, "timeout_classified") == [{"backend": "sup", "outcome": outcome}]
    expected_marks = [] if marked is None else [{"backend": "sup", "reason": marked}]
    assert events(span, "backend_marked_down") == expected_marks
    assert events(span, "failover") == []
    assert len(events(span, "exhausted")) == 1
