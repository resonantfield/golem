"""Tests for golem.llm.admission.AdmissionRouter.

The admission layer is exercised against a real :class:`ModelRouter` and
:class:`HealthMonitor` wired to fake clients. The fake client tracks slot
occupancy and can be scripted to block (to hold a slot) or to raise (to drive
failover), giving deterministic control over contention and health.
"""

import asyncio
import logging
from collections.abc import Iterable
from datetime import UTC, datetime

import httpx
import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from golem.config import BackendConfig
from golem.exceptions import (
    BackendsExhaustedError,
    DeadlineExceededError,
    LLMClientError,
)
from golem.health.models import HealthReason, HealthState, HealthStatus
from golem.health.probes import BackendHealth
from golem.llm.admission import AdmissionRouter
from golem.llm.models import TokenUsage
from golem.llm.router import ModelRouter


class FakeClient:
    """A stand-in LLMClient that tracks slot occupancy and can be scripted.

    Satisfies the HealthCheckable and SupportsMarkUnavailable shapes the monitor
    needs, and the ``chat`` shape the admission layer calls.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self._health = HealthStatus(status=HealthState.AVAILABLE, checked_at=datetime.now(UTC))
        self.calls = 0
        self.in_flight = 0
        self.peak_in_flight = 0
        self.gate: asyncio.Event | None = None
        self.error: Exception | None = None
        self.last_kwargs: dict[str, object] = {}

    @property
    def health(self) -> HealthStatus:
        return self._health

    async def health_check(self, timeout: float | None = None) -> HealthStatus:
        return self._health

    def mark_unavailable(self, reason: HealthReason = HealthReason.UNREACHABLE) -> None:
        self._health = HealthStatus(
            status=HealthState.UNAVAILABLE,
            reason=reason,
            checked_at=datetime.now(UTC),
        )

    async def chat(
        self,
        messages: list[BaseMessage],
        tools: object = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        structured_output: object = None,
        stall_timeout_seconds: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        presence_penalty: float | None = None,
        chat_template_kwargs: dict[str, bool | int | str] | None = None,
        thinking_budget: object = None,
        keep_thinking: bool = False,
    ) -> tuple[AIMessage, TokenUsage]:
        self.last_kwargs = {
            "thinking_budget": thinking_budget,
            "top_p": top_p,
            "top_k": top_k,
            "presence_penalty": presence_penalty,
            "chat_template_kwargs": chat_template_kwargs,
        }
        self.calls += 1
        self.in_flight += 1
        self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        try:
            if self.gate is not None:
                await self.gate.wait()
            if self.error is not None:
                raise self.error
            return AIMessage(content=f"ok:{self.name}"), TokenUsage()
        finally:
            self.in_flight -= 1


class FakeMonitor:
    """Minimal stand-in implementing the admission layer's monitor contract.

    The admission layer reads only ``is_available`` and ``mark_unavailable`` for
    placement, plus ``probe_now`` and ``is_stalled`` for the timeout
    classification. This fake drives them directly, decoupling the admission
    tests from the real monitor's probe machinery.
    """

    def __init__(self, names: Iterable[str]) -> None:
        self._names = set(names)
        self._down: set[str] = set()
        self._stalled: set[str] = set()
        self.probe_results: dict[str, BackendHealth] = {}

    def is_available(self, name: str) -> bool:
        return name in self._names and name not in self._down

    def mark_unavailable(self, name: str, reason: HealthReason = HealthReason.UNREACHABLE) -> None:
        self._down.add(name)

    def is_stalled(self, name: str) -> bool:
        return name in self._stalled

    async def probe_now(self, name: str) -> BackendHealth:
        return self.probe_results[name]


def _config(slots: int) -> BackendConfig:
    return BackendConfig(
        url="http://localhost:9999/v1",
        model_name="fake",
        capabilities=frozenset({"text"}),
        slots=slots,
        server_type="llama-server",
    )


def _build(
    slots: dict[str, int],
    role_backends: dict[str, list[str]],
    *,
    max_call_retries: int = 2,
) -> tuple[AdmissionRouter, dict[str, FakeClient], FakeMonitor]:
    """Build an AdmissionRouter over fake clients with a real router and a fake monitor."""
    clients = {name: FakeClient(name) for name in slots}
    configs = {name: _config(n) for name, n in slots.items()}
    router = ModelRouter(clients=clients, configs=configs)  # type: ignore[arg-type]
    monitor = FakeMonitor(slots)
    admission = AdmissionRouter(router, monitor, role_backends, max_call_retries=max_call_retries)  # type: ignore[arg-type]
    return admission, clients, monitor


def _dl(seconds: float = 10.0) -> float:
    """A deadline ``seconds`` into the future on the running loop's clock."""
    return asyncio.get_running_loop().time() + seconds


def _q() -> list[BaseMessage]:
    return [HumanMessage(content="q")]


# ---------------------------------------------------------------------------
# Capacity and placement
# ---------------------------------------------------------------------------


async def test_capacity_is_sum_of_free_slots_over_available_backends() -> None:
    admission, clients, _ = _build(
        {"sup": 1, "A": 2, "B": 3},
        {"supervisor": ["sup"], "worker": ["A", "B"]},
    )
    for client in clients.values():
        client.gate = asyncio.Event()
    deadline = _dl()
    tasks = [
        asyncio.create_task(admission.chat("worker", _q(), deadline=deadline)) for _ in range(6)
    ]
    await asyncio.sleep(0.05)
    # Sum of worker slots is 2 + 3 = 5 in flight; the sixth call waits.
    assert clients["A"].in_flight == 2
    assert clients["B"].in_flight == 3
    assert clients["sup"].in_flight == 0  # supervisor unused while workers are healthy
    for client in clients.values():
        if client.gate is not None:
            client.gate.set()
    results = await asyncio.gather(*tasks)
    assert len(results) == 6
    assert clients["A"].in_flight == 0
    assert clients["B"].in_flight == 0


async def test_unavailable_backend_is_skipped_in_capacity() -> None:
    admission, clients, monitor = _build(
        {"sup": 1, "A": 2, "B": 3},
        {"supervisor": ["sup"], "worker": ["A", "B"]},
    )
    monitor.mark_unavailable("B")
    for client in clients.values():
        client.gate = asyncio.Event()
    deadline = _dl()
    tasks = [
        asyncio.create_task(admission.chat("worker", _q(), deadline=deadline)) for _ in range(4)
    ]
    await asyncio.sleep(0.05)
    # Only A's 2 slots are admissible; B is skipped entirely.
    assert clients["A"].in_flight == 2
    assert clients["B"].in_flight == 0
    for client in clients.values():
        if client.gate is not None:
            client.gate.set()
    await asyncio.gather(*tasks)
    assert clients["A"].calls == 4
    assert clients["B"].calls == 0


# ---------------------------------------------------------------------------
# Slot lifecycle
# ---------------------------------------------------------------------------


async def test_slot_held_for_exactly_one_call_then_released() -> None:
    admission, clients, _ = _build({"sup": 2}, {"supervisor": ["sup"], "worker": ["sup"]})
    clients["sup"].gate = asyncio.Event()
    task = asyncio.create_task(admission.chat("supervisor", _q(), deadline=_dl()))
    await asyncio.sleep(0.02)
    assert clients["sup"].in_flight == 1  # exactly one slot occupied during the call
    clients["sup"].gate.set()
    await task
    assert clients["sup"].in_flight == 0  # released after the call


async def test_slot_released_on_model_error_and_not_retried() -> None:
    admission, clients, _ = _build({"sup": 1}, {"supervisor": ["sup"], "worker": ["sup"]})
    clients["sup"].error = LLMClientError("boom", backend_name="sup", status_code=500)
    try:
        await admission.chat("supervisor", _q(), deadline=_dl())
    except LLMClientError:
        pass
    else:  # pragma: no cover - the call must raise
        raise AssertionError("expected LLMClientError to propagate")
    assert clients["sup"].calls == 1  # a reachable backend's error is not retried
    assert clients["sup"].in_flight == 0  # slot returned on the error path
    # The slot is genuinely back: a subsequent healthy call succeeds.
    clients["sup"].error = None
    msg, _ = await admission.chat("supervisor", _q(), deadline=_dl())
    assert msg.content == "ok:sup"
    assert clients["sup"].calls == 2


async def test_no_slot_leak_under_contention() -> None:
    admission, clients, _ = _build({"sup": 1, "W": 3}, {"supervisor": ["sup"], "worker": ["W"]})
    gate = asyncio.Event()
    clients["W"].gate = gate
    deadline = _dl(20.0)
    n = 12
    tasks = [
        asyncio.create_task(admission.chat("worker", _q(), deadline=deadline)) for _ in range(n)
    ]
    await asyncio.sleep(0.05)
    assert clients["W"].in_flight == 3  # never more than M admitted at once
    gate.set()
    results = await asyncio.gather(*tasks)
    assert len(results) == n
    assert clients["W"].calls == n
    assert clients["W"].in_flight == 0
    assert clients["W"].peak_in_flight == 3  # M slots never exceeded across the whole run
    # Pool returned to full: a fresh batch of M gated calls all get admitted.
    gate2 = asyncio.Event()
    clients["W"].gate = gate2
    batch = [
        asyncio.create_task(admission.chat("worker", _q(), deadline=deadline)) for _ in range(3)
    ]
    await asyncio.sleep(0.05)
    assert clients["W"].in_flight == 3
    gate2.set()
    await asyncio.gather(*batch)


# ---------------------------------------------------------------------------
# Failover and retry cap
# ---------------------------------------------------------------------------


async def test_request_path_failure_marks_down_and_fails_over() -> None:
    admission, clients, monitor = _build(
        {"sup": 1, "A": 1, "B": 1},
        {"supervisor": ["sup"], "worker": ["A", "B"]},
        max_call_retries=2,
    )
    clients["A"].error = httpx.ConnectError("connection refused")
    msg, _ = await admission.chat("worker", _q(), deadline=_dl())
    assert msg.content == "ok:B"  # failed over to the next candidate
    assert clients["A"].calls == 1
    assert clients["B"].calls == 1
    assert monitor.is_available("A") is False  # A marked down on the request path
    assert monitor.is_available("B") is True


async def test_retry_cap_exhaustion_raises_backends_exhausted() -> None:
    admission, clients, _ = _build(
        {"sup": 1, "A": 1, "B": 1, "C": 1},
        {"supervisor": ["sup"], "worker": ["A", "B", "C"]},
        max_call_retries=2,
    )
    for name in ("A", "B", "C"):
        clients[name].error = httpx.ConnectError("connection refused")
    try:
        await admission.chat("worker", _q(), deadline=_dl())
    except BackendsExhaustedError:
        pass
    else:  # pragma: no cover - the call must raise
        raise AssertionError("expected BackendsExhaustedError")
    # Exactly max_call_retries attempts were made, on A then B; C never reached.
    assert clients["A"].calls == 1
    assert clients["B"].calls == 1
    assert clients["C"].calls == 0


async def test_exhaustion_logs_underlying_transport_cause(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The give-up records the underlying transport error (type and traceback) and
    # a status_code field (None for a connection error), so a BackendsExhaustedError
    # the caller catches is still traceable to its cause.
    admission, clients, _ = _build(
        {"sup": 1, "A": 1},
        {"supervisor": ["sup"], "worker": ["A"]},
        max_call_retries=1,
    )
    clients["A"].error = httpx.ConnectError("connection refused")
    with (
        caplog.at_level(logging.ERROR, logger="golem.llm.admission"),
        pytest.raises(BackendsExhaustedError),
    ):
        await admission.chat("worker", _q(), deadline=_dl())

    record = next(r for r in caplog.records if "candidate backends exhausted" in r.getMessage())
    assert record.exc_info is not None
    assert record.exc_info[0] is httpx.ConnectError  # the real transport cause
    assert record.error_type == "ConnectError"
    assert record.status_code is None  # no HTTP status on a connection error


# ---------------------------------------------------------------------------
# Floor, deadline, and serialization
# ---------------------------------------------------------------------------


async def test_worker_floor_falls_back_to_supervisor() -> None:
    admission, clients, monitor = _build(
        {"sup": 1, "W": 1},
        {"supervisor": ["sup"], "worker": ["W"]},
    )
    monitor.mark_unavailable("W")
    msg, _ = await admission.chat("worker", _q(), deadline=_dl())
    assert msg.content == "ok:sup"  # ran on the supervisor backend
    assert clients["sup"].calls == 1
    assert clients["W"].calls == 0


async def test_healthy_worker_is_used_not_the_floor() -> None:
    admission, clients, _ = _build({"sup": 1, "W": 1}, {"supervisor": ["sup"], "worker": ["W"]})
    msg, _ = await admission.chat("worker", _q(), deadline=_dl())
    assert msg.content == "ok:W"  # the healthy worker is preferred over the floor
    assert clients["W"].calls == 1
    assert clients["sup"].calls == 0


async def test_refloor_when_worker_pool_empties_mid_wait() -> None:
    """A worker waiting on a slot re-floors to the supervisor if its one worker
    backend goes unavailable while it waits, instead of deadlocking on a frozen
    candidate list. This is the section A re-floor: candidates are recomputed on
    every acquire pass, so the floor stays live."""
    admission, clients, monitor = _build(
        {"sup": 1, "W": 1}, {"supervisor": ["sup"], "worker": ["W"]}
    )
    gate = asyncio.Event()
    clients["W"].gate = gate
    # Occupy W's only slot with a held worker call.
    holder = asyncio.create_task(admission.chat("worker", _q(), deadline=_dl(5.0)))
    await asyncio.sleep(0.02)
    assert clients["W"].in_flight == 1
    # A second worker call parks: while W is healthy, sup is not a candidate.
    waiter = asyncio.create_task(admission.chat("worker", _q(), deadline=_dl(5.0)))
    await asyncio.sleep(0.02)
    assert clients["sup"].in_flight == 0
    # The worker pool empties mid-wait, then the held call releases and notifies.
    monitor.mark_unavailable("W")
    gate.set()
    held, _ = await holder
    floored, _ = await waiter
    assert held.content == "ok:W"
    assert floored.content == "ok:sup"  # re-floored onto the supervisor backend
    assert clients["sup"].calls == 1


async def test_wait_past_deadline_raises_deadline_exceeded() -> None:
    admission, clients, _ = _build({"sup": 1}, {"supervisor": ["sup"], "worker": ["sup"]})
    gate = asyncio.Event()
    clients["sup"].gate = gate
    holder = asyncio.create_task(admission.chat("supervisor", _q(), deadline=_dl(10.0)))
    await asyncio.sleep(0.02)
    assert clients["sup"].in_flight == 1  # the only slot is occupied
    short_deadline = asyncio.get_running_loop().time() + 0.05
    try:
        await admission.chat("supervisor", _q(), deadline=short_deadline)
    except DeadlineExceededError:
        pass
    else:  # pragma: no cover - the call must raise
        raise AssertionError("expected DeadlineExceededError")
    gate.set()
    await holder


async def test_supervisor_single_slot_serializes_concurrent_calls() -> None:
    admission, clients, _ = _build({"sup": 1}, {"supervisor": ["sup"], "worker": ["sup"]})
    gate = asyncio.Event()
    clients["sup"].gate = gate
    deadline = _dl(20.0)
    t1 = asyncio.create_task(admission.chat("supervisor", _q(), deadline=deadline))
    t2 = asyncio.create_task(admission.chat("supervisor", _q(), deadline=deadline))
    await asyncio.sleep(0.05)
    assert clients["sup"].in_flight == 1  # one runs, the other waits on the slot
    gate.set()
    await asyncio.gather(t1, t2)
    assert clients["sup"].calls == 2
    assert clients["sup"].peak_in_flight == 1  # never overlapped


# ---------------------------------------------------------------------------
# Thinking-off resolution at placement time
# ---------------------------------------------------------------------------


def _build_with_thinking_off(
    thinking_off_kwargs: dict[str, bool | int | str],
) -> tuple[AdmissionRouter, FakeClient]:
    """One worker backend whose config carries the given thinking_off_kwargs."""
    client = FakeClient("w")
    config = BackendConfig(
        url="http://localhost:9999/v1",
        model_name="fake",
        capabilities=frozenset({"text"}),
        slots=1,
        server_type="llama-server",
        thinking_off_kwargs=thinking_off_kwargs,
    )
    router = ModelRouter(clients={"w": client}, configs={"w": config})  # type: ignore[arg-type]
    monitor = FakeMonitor(["w"])
    admission = AdmissionRouter(
        router,
        monitor,  # type: ignore[arg-type]
        {"supervisor": ["w"], "worker": ["w"]},
        max_call_retries=2,
    )
    return admission, client


async def test_thinking_false_sends_the_placed_backends_thinking_off_kwargs() -> None:
    admission, client = _build_with_thinking_off({"enable_thinking": False})
    msg, _ = await admission.chat("worker", _q(), deadline=_dl(), thinking=False)
    assert client.last_kwargs["chat_template_kwargs"] == {"enable_thinking": False}
    assert msg.response_metadata["backend"] == "w"
    assert msg.response_metadata["thinking_off_sent"] is True


async def test_thinking_false_with_empty_kwargs_sends_nothing() -> None:
    # An empty dict means "this backend cannot disable thinking per request".
    admission, client = _build_with_thinking_off({})
    msg, _ = await admission.chat("worker", _q(), deadline=_dl(), thinking=False)
    assert client.last_kwargs["chat_template_kwargs"] is None
    assert msg.response_metadata["thinking_off_sent"] is False


async def test_thinking_default_sends_no_template_kwargs() -> None:
    admission, client = _build_with_thinking_off({"enable_thinking": False})
    msg, _ = await admission.chat("worker", _q(), deadline=_dl())
    assert client.last_kwargs["chat_template_kwargs"] is None
    assert msg.response_metadata["backend"] == "w"
    assert msg.response_metadata["thinking_off_sent"] is False


async def test_sampling_params_pass_through_to_the_client() -> None:
    admission, client = _build_with_thinking_off({})
    await admission.chat(
        "worker", _q(), deadline=_dl(), top_p=0.95, top_k=20, presence_penalty=1.0
    )
    assert client.last_kwargs["top_p"] == 0.95
    assert client.last_kwargs["top_k"] == 20
    assert client.last_kwargs["presence_penalty"] == 1.0


async def test_thinking_budget_passes_through_to_the_client() -> None:
    from golem.llm.models import ThinkingBudget

    admission, client = _build_with_thinking_off({})
    budget = ThinkingBudget(tokens=4096, message="close")
    await admission.chat("supervisor", _q(), deadline=_dl(), thinking_budget=budget)
    assert client.last_kwargs["thinking_budget"] is budget

    await admission.chat("supervisor", _q(), deadline=_dl())
    assert client.last_kwargs["thinking_budget"] is None
