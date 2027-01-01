"""Slot-and-health-aware admission layer for research LLM calls.

The research topology routes every supervisor and worker LLM call through an
:class:`AdmissionRouter` instead of calling a backend client directly. The
admission router does three things the bare :class:`~golem.llm.router.ModelRouter`
does not: it places a call on a healthy backend chosen by role priority, it
admits the call against a per-backend slot pool so one research topology's calls
never exceed each backend's configured ``slots``, and it fails over to the next
candidate when a live call reveals a backend is unreachable. Each research
topology builds its own router and so its own pool, and Quick (react) calls do
not pass through this layer, so calls from another topology are not counted
against these slots.

A slot is one in-flight LLM call. It is held only for the duration of the call
and released between calls, so worker conversation state never occupies a slot.
The pool is a per-backend free-count guarded by a single :class:`asyncio.Condition`
rather than per-backend semaphores, because a semaphore cannot express
wait-on-any-of-several-backends in priority order without leaking a pending
acquire when a different backend frees first.
"""

import asyncio
import logging
from collections.abc import Mapping, Sequence
from typing import Any, Literal, NoReturn

import httpx
from langchain_core.messages import AIMessage, BaseMessage

from golem import tracing
from golem.exceptions import (
    BackendsExhaustedError,
    DeadlineExceededError,
    LLMStallError,
    LLMTimeoutError,
)
from golem.health.models import HealthReason
from golem.health.monitor import HealthMonitor
from golem.health.probes import BackendState
from golem.llm.models import ThinkingBudget, TokenUsage, ToolSchema
from golem.llm.router import ModelRouter

logger = logging.getLogger(__name__)

Role = Literal["supervisor", "worker"]

# Slot-wait window used when a call passes no run deadline (synthesize is
# deadline-exempt: it must produce a report even after the run deadline passed).
# A generous fixed constant so acquisition never waits out an already-expired
# run remainder, and never blocks forever either.
_NONE_DEADLINE_SLOT_WAIT_SECONDS: float = 120.0


class AdmissionRouter:
    """Places, admits, and fails over research LLM calls across backends.

    The constructor sizes the slot pool from each referenced backend's
    configured ``slots`` (read through the router). Placement consults the
    monitor for live availability; a request-path reachability failure marks the
    backend down on the monitor and fails over, and the monitor's periodic probe
    restores it later.

    Args:
        router: The model router used to reach each backend's client and read
            its configuration.
        monitor: The health monitor consulted for per-backend availability and
            notified of request-path reachability failures.
        role_backends: Resolved role-to-backends mapping. ``supervisor`` is a
            one-element list; ``worker`` is a priority-ordered list. Every name
            must be known to ``router``.
        max_call_retries: Total call attempts a single :meth:`chat` makes, the
            first included, before raising :class:`BackendsExhaustedError` on
            repeated reachability failures, call timeouts, or stream stalls.
        supervisor_stall_timeout_seconds: Liveness bound passed to the client on
            supervisor-role calls so they stream and abort on silence; worker-role
            calls pass ``None`` and stay non-streaming.
    """

    def __init__(
        self,
        router: ModelRouter,
        monitor: HealthMonitor,
        role_backends: Mapping[str, Sequence[str]],
        *,
        max_call_retries: int,
        supervisor_stall_timeout_seconds: float = 90.0,
    ) -> None:
        self._router = router
        self._monitor = monitor
        self._supervisor_backend = role_backends["supervisor"][0]
        self._worker_backends = list(role_backends["worker"])
        self._max_call_retries = max_call_retries
        self._supervisor_stall_timeout_seconds = supervisor_stall_timeout_seconds

        # One free-slot counter per distinct backend across both roles, sized
        # from config. dict.fromkeys dedupes while preserving first-seen order.
        names = list(dict.fromkeys([self._supervisor_backend, *self._worker_backends]))
        self._free: dict[str, int] = {name: router.backend_config(name).slots for name in names}
        self._cond = asyncio.Condition()

    @staticmethod
    def _now() -> float:
        """Return the running loop's monotonic clock, matching the deadline base."""
        return asyncio.get_running_loop().time()

    def _worker_pool_available(self) -> bool:
        """Return whether any configured worker backend is currently available."""
        return any(self._monitor.is_available(name) for name in self._worker_backends)

    def _candidates(self, role: Role) -> list[str]:
        """Return the placement candidates for a role, in priority order.

        For ``worker`` this is the priority-ordered worker backends, unless none
        is currently available, in which case it falls back to the supervisor
        backend (the degraded floor): worker and supervisor calls then share the
        supervisor backend's slots and serialize.

        Args:
            role: The call's role.

        Returns:
            A non-empty list of backend names to try, highest priority first.
        """
        if role == "supervisor":
            return [self._supervisor_backend]
        if self._worker_pool_available():
            return list(self._worker_backends)
        logger.warning(
            "no worker backend available; falling back to the supervisor backend",
            extra={"supervisor_backend": self._supervisor_backend},
        )
        return [self._supervisor_backend]

    async def _acquire(self, role: Role, deadline: float) -> str:
        """Acquire one slot from the first available candidate, deadline-bounded.

        Recomputes the placement candidates on every pass via :meth:`_candidates`
        so the worker floor stays live. If a non-empty worker pool empties later,
        during the acquire wait or via a concurrent call's failover, the next
        re-scan falls back to the supervisor backend rather than scanning a
        frozen, now-empty candidate list and waiting out the deadline. Scans the
        candidates in priority order for the first that is both health-available
        and has a free slot, decrements it, and returns its name. If none
        qualifies, waits on the condition until a slot frees, bounded by the
        deadline, then re-scans.

        Args:
            role: The call's role, re-resolved to candidates on each pass.
            deadline: Loop-clock time after which the wait must give up.

        Returns:
            The name of the backend whose slot was decremented.

        Raises:
            DeadlineExceededError: If the deadline passes before a slot is acquired.
        """
        async with self._cond:
            while True:
                for name in self._candidates(role):
                    if self._monitor.is_available(name) and self._free[name] > 0:
                        self._free[name] -= 1
                        return name
                remaining = deadline - self._now()
                if remaining <= 0:
                    raise DeadlineExceededError(
                        f"No slot acquired before the deadline for role {role!r}."
                    )
                try:
                    await asyncio.wait_for(self._cond.wait(), timeout=remaining)
                except TimeoutError as exc:
                    raise DeadlineExceededError(
                        f"No slot acquired before the deadline for role {role!r}."
                    ) from exc

    async def _release(self, name: str) -> None:
        """Return a slot to a backend and wake any waiters.

        Args:
            name: The backend whose slot is being returned.
        """
        async with self._cond:
            self._free[name] += 1
            self._cond.notify_all()

    async def chat(
        self,
        role: Role,
        messages: list[BaseMessage],
        *,
        tools: list[ToolSchema] | None = None,
        deadline: float | None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        structured_output: dict[str, Any] | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        presence_penalty: float | None = None,
        thinking: bool = True,
        thinking_budget: ThinkingBudget | None = None,
        keep_thinking: bool = False,
    ) -> tuple[AIMessage, TokenUsage]:
        """Run one LLM call for a role through placement, admission, and failover.

        Note:
            ``tools`` is typed ``list[ToolSchema]`` rather than a loose
            ``list[dict]`` so it forwards unchanged to ``LLMClient.chat``, which
            takes :class:`~golem.llm.models.ToolSchema`. The schemas come from
            ``ToolRegistry.to_schemas`` in that shape.

        Args:
            role: ``"supervisor"`` or ``"worker"``; selects the candidate
                backends and their priority order.
            messages: Conversation history in langchain-core format.
            tools: Optional tool schemas to bind for this call.
            deadline: Loop-clock time (``loop.time()`` base) the slot wait is
                bounded by, or ``None`` for a deadline-exempt call (synthesize),
                which waits under a fixed generous window instead of an
                already-expired run remainder. The call itself is not interrupted
                once admitted.
            temperature: Sampling temperature.
            max_tokens: Optional cap on generated tokens.
            structured_output: Optional JSON schema forwarded to the client as a
                structured-output constraint; the client applies it only on a
                backend that declares support.
            top_p: Optional nucleus sampling cap, forwarded when set.
            top_k: Optional top-k sampling cap, forwarded when set.
            presence_penalty: Optional presence penalty, forwarded when set.
            thinking: When ``False``, the placed backend's configured
                ``thinking_off_kwargs`` are sent as ``chat_template_kwargs``
                (an empty dict sends nothing). Resolved here, after placement
                and failover, because only the admission layer knows which
                backend serves the call.
            thinking_budget: Optional cap on the call's thinking, forwarded to
                the client, which sends it only when the placed backend
                declares ``supports_thinking_budget``.
            keep_thinking: Whether to send the thinking the assistant messages
                hold back to the model. The placed backend's client decides: it
                knows the field name its server uses and the backend's
                ``keep_thinking`` setting.

        Returns:
            Tuple of ``(AIMessage, TokenUsage)`` from the chosen backend. The
            message's ``response_metadata`` carries ``backend`` (the serving
            backend's name) and ``thinking_off_sent`` (whether thinking-off
            kwargs were actually sent), for the finalize attempt log.

        Raises:
            DeadlineExceededError: If no slot is acquired before the deadline.
            BackendsExhaustedError: If reachability failures, call timeouts, or
                stream stalls use up the retry budget.
            LLMClientError: If a reachable backend returns an error; this is the
                caller's concern and is not retried.
        """
        with tracing.span("admission.chat", kind=tracing.CHAIN) as sp:
            traced = sp is not None
            if traced:
                # The same resolution _candidates makes on the first scan, read
                # without its fallback warning so tracing adds no log line.
                floor = role == "worker" and not self._worker_pool_available()
                tracing.set_attributes(
                    {
                        "golem.role": role,
                        "golem.admission.deadline_exempt": deadline is None,
                        "golem.admission.thinking": "default" if thinking else "off",
                        "golem.admission.candidates": (
                            [self._supervisor_backend]
                            if role == "supervisor" or floor
                            else list(self._worker_backends)
                        ),
                    }
                )
            slot_wait_ms = 0.0
            # A supervisor call streams and is bounded by liveness (the stall clock);
            # a worker call stays non-streaming.
            stall_timeout = (
                self._supervisor_stall_timeout_seconds if role == "supervisor" else None
            )
            # A deadline-exempt call waits under the fixed window, never an expired
            # run remainder.
            effective_deadline = (
                deadline
                if deadline is not None
                else self._now() + _NONE_DEADLINE_SLOT_WAIT_SECONDS
            )
            attempts = 0
            while True:
                wait_started = self._now()
                name = await self._acquire(role, effective_deadline)
                attempts += 1
                if traced:
                    wait_ms = round((self._now() - wait_started) * 1000, 1)
                    slot_wait_ms += wait_ms
                    tracing.add_event(
                        "slot_acquired", {"backend": name, "attempt": attempts, "wait_ms": wait_ms}
                    )
                    # Set per attempt so a call that then fails still shows them;
                    # the final attempt's values stand.
                    tracing.set_attributes(
                        {
                            "golem.backend.name": name,
                            "golem.admission.attempts": attempts,
                            "golem.admission.slot_wait_ms": round(slot_wait_ms, 1),
                            "golem.admission.worker_floor": role == "worker"
                            and name not in self._worker_backends,
                        }
                    )
                # Resolved per placed backend: a failover re-resolves against the
                # next backend's own thinking_off_kwargs.
                thinking_off_kwargs: dict[str, bool | int | str] | None = None
                if not thinking:
                    configured = self._router.backend_config(name).thinking_off_kwargs
                    thinking_off_kwargs = configured or None
                try:
                    ai_message, usage = await self._router.get(name).chat(
                        messages,
                        tools,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        structured_output=structured_output,
                        stall_timeout_seconds=stall_timeout,
                        top_p=top_p,
                        top_k=top_k,
                        presence_penalty=presence_penalty,
                        chat_template_kwargs=thinking_off_kwargs,
                        thinking_budget=thinking_budget,
                        keep_thinking=keep_thinking,
                    )
                    ai_message.response_metadata["backend"] = name
                    ai_message.response_metadata["thinking_off_sent"] = (
                        thinking_off_kwargs is not None
                    )
                    return ai_message, usage
                except (LLMTimeoutError, LLMStallError) as exc:
                    # A call timeout or a stream stall is ambiguous: the backend may
                    # be dead, stalled, or legitimately mid-generation (a multi-minute
                    # supervisor call is a design constant). Probe fresh and only
                    # punish DEAD or BUSY-and-stalled; otherwise leave it available
                    # and retry. A stall whose probe shows progress is contradictory
                    # on a single-slot backend, logged loudly.
                    await self._classify_timeout(
                        name, attempts, stalled_call=isinstance(exc, LLMStallError)
                    )
                    if attempts >= self._max_call_retries:
                        self._raise_exhausted(role, name, exc, attempts)
                except httpx.RequestError as exc:
                    # A connect-class transport failure: the backend did not answer.
                    # Mark it down so placement skips it, then fail over to the next
                    # candidate. A reachable backend's HTTP error is not caught here.
                    self._monitor.mark_unavailable(name, HealthReason.UNREACHABLE)
                    tracing.add_event(
                        "backend_marked_down",
                        {"backend": name, "reason": HealthReason.UNREACHABLE.value},
                    )
                    tracing.add_event(
                        "failover",
                        {"backend": name, "attempt": attempts, "error_type": type(exc).__name__},
                    )
                    logger.warning(
                        "backend unreachable; marked unavailable",
                        extra={
                            "backend": name,
                            "attempt": attempts,
                            "reason": HealthReason.UNREACHABLE.value,
                            "error_type": type(exc).__name__,
                        },
                    )
                    if attempts >= self._max_call_retries:
                        self._raise_exhausted(role, name, exc, attempts)
                finally:
                    await self._release(name)

    async def _classify_timeout(
        self, name: str, attempt: int, *, stalled_call: bool = False
    ) -> None:
        """Decide whether a timed-out or stalled backend should be marked down.

        Probes the backend fresh (never cached) and applies the timeout rule:
        DEAD or BUSY-and-stalled are marked unavailable; a BUSY backend still
        generating (or whose progress is unknown) and an IDLE or UNKNOWN backend
        are left available so the retry can reuse them. Every outcome is logged
        with the probe details. When the trigger was a stream stall rather than a
        transport timeout, a BUSY-progressing probe is a contradiction on a
        single-slot backend (the stream went silent yet the probe reports token
        progress); that fact is logged loudly and the backend is still left
        available to retry.

        Args:
            name: The backend whose call timed out or stalled.
            attempt: The current attempt number, for the log.
            stalled_call: Whether the trigger was a stream stall (vs. a transport
                timeout), which changes only the BUSY-progressing wording.
        """
        health = await self._monitor.probe_now(name)
        # Explicit backend + state so the timeout-classification lines carry a
        # payload the same way the monitor's transition events do (both render
        # via the logging config's ExtraAdder).
        extra = {"backend": name, "attempt": attempt, "state": health.state.value}
        trigger = "stall" if stalled_call else "timeout"
        if health.state is BackendState.DEAD:
            outcome = "dead"
            self._monitor.mark_unavailable(name, HealthReason.UNREACHABLE)
            tracing.add_event(
                "backend_marked_down", {"backend": name, "reason": HealthReason.UNREACHABLE.value}
            )
            logger.warning(
                "backend dead after call timeout; marked unavailable",
                extra={**extra, "trigger": trigger},
            )
        elif health.state is BackendState.BUSY and self._monitor.is_stalled(name):
            outcome = "stalled"
            self._monitor.mark_unavailable(name, HealthReason.TIMEOUT)
            tracing.add_event(
                "backend_marked_down", {"backend": name, "reason": HealthReason.TIMEOUT.value}
            )
            logger.warning(
                "backend stalled (busy, no token progress); marked unavailable",
                extra={**extra, "trigger": trigger},
            )
        elif health.state is BackendState.BUSY and stalled_call:
            outcome = "stall_contradiction"
            logger.warning(
                "stream stalled but backend probe shows token progress; contradictory on a "
                "single-slot backend, leaving available and retrying",
                extra={**extra, "trigger": trigger, "contradiction": True},
            )
        elif health.state is BackendState.BUSY:
            outcome = "generating"
            logger.warning(
                "call timed out while backend generating; backend remains available", extra=extra
            )
        else:
            outcome = "not_busy"
            logger.warning(
                "call timed out but backend is not busy; backend remains available",
                extra={**extra, "trigger": trigger},
            )
        # One outcome value per log branch above. Runs inside the caller's
        # admission.chat span.
        tracing.add_event("timeout_classified", {"backend": name, "outcome": outcome})

    def _raise_exhausted(self, role: Role, name: str, exc: Exception, attempts: int) -> NoReturn:
        """Log the underlying cause and raise BackendsExhaustedError.

        The give-up records the underlying error (type, message, traceback, and
        HTTP status if the wrapper carries one) before wrapping it, so the cause
        survives even when the caller only sees the ``BackendsExhaustedError``;
        the raise chains ``from exc`` so the chain is preserved too.

        Args:
            role: The call's role.
            name: The last backend attempted.
            exc: The underlying failure: a transport error, a call timeout, or
                a stream stall.
            attempts: The number of attempts made.

        Raises:
            BackendsExhaustedError: Always.
        """
        logger.error(
            "all candidate backends exhausted; giving up on the call",
            extra={
                "role": role,
                "attempts": attempts,
                "last_backend": name,
                "error_type": type(exc).__name__,
                "status_code": getattr(exc, "status_code", None),
            },
            exc_info=exc,
        )
        tracing.add_event(
            "exhausted",
            {"attempts": attempts, "last_backend": name, "error_type": type(exc).__name__},
        )
        raise BackendsExhaustedError(
            f"Exhausted {attempts} call attempts for role {role!r}; no reachable backend."
        ) from exc
