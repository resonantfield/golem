"""Base class for tools that call an external HTTP service.

``ExternalTool`` adds connection config, a health check, an invoke-time
availability gate, and soft-message helpers on top of :class:`BaseTool`.
Subclasses implement :meth:`metadata` (as for any tool) and :meth:`_execute`
(the actual operation); they do NOT override :meth:`execute`, which is where
the gate lives. A missing base URL is not an error: the tool constructs fine
and reports ``NOT_CONFIGURED`` at probe and invoke time, so
``ToolRegistry.from_manifest`` keeps calling ``cls()`` with no arguments.
"""

import asyncio
from abc import ABC, abstractmethod
from datetime import UTC, datetime

from pydantic import BaseModel

from golem.agent.research.models import Source
from golem.health.checkable import probe_http_health
from golem.health.models import HealthReason, HealthState, HealthStatus
from golem.status import StatusEmitter
from golem.tools.base import BaseTool, ToolError, ToolResult

# Fixed re-probe budget for a cached-unavailable tool at invoke time, in seconds.
REPROBE_TIMEOUT: float = 5.0

# Short human phrases for each health reason, used in the soft unavailable message.
_REASON_PHRASES: dict[HealthReason, str] = {
    HealthReason.TIMEOUT: "timed out",
    HealthReason.AUTH: "authentication failed",
    HealthReason.UNREACHABLE: "service unreachable",
    HealthReason.NOT_CONFIGURED: "not configured",
    HealthReason.ERROR: "error",
}


class ExternalTool[ArgsT: BaseModel](BaseTool[ArgsT], ABC):
    """A :class:`BaseTool` backed by an external HTTP service.

    Subclasses set :attr:`health_path`, implement :meth:`metadata` and
    :meth:`_execute`, and resolve their base URL (and optional token) from the
    environment in ``__init__``.

    Args:
        base_url: Base URL of the external service, or ``None`` when not
            configured. Subclasses pass the env-resolved value here.
        token: Optional auth token sent as a ``token`` query param.
    """

    # Subclass sets this, e.g. "/healthz" or "/active".
    health_path: str

    max_concurrency: int = 64
    """Maximum concurrent in-flight calls for this tool, across all callers.

    Tool instances are process singletons shared by every worker, so this bounds
    total outbound concurrency for the tool. The base default is deliberately
    non-binding: with ``max_workers: 9`` and a handful of tool calls per turn,
    observed fan-out cannot reach it. Subclasses that talk to rate-sensitive
    upstreams override it with a measured value.
    """

    acquire_timeout: float = 60.0
    """Seconds to wait for a concurrency permit before failing the call.

    Queue depth is bounded by ``max_workers`` times tool calls per turn, and hold
    time is bounded by the subclass request timeout, so a permit always becomes
    available in finite time. This is insurance against the pathological case
    where every holder runs to timeout, not a routine path.
    """

    def __init__(self, base_url: str | None = None, token: str | None = None) -> None:
        super().__init__()
        self._base_url = base_url
        self._token = token
        self._health = HealthStatus()  # UNKNOWN until first probe
        # Read through self, not the class, so a subclass override takes effect.
        self._gate = asyncio.Semaphore(self.max_concurrency)

    # ------------------------------------------------------------------
    # HealthCheckable
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        """Tool name, sourced from metadata to satisfy ``HealthCheckable``."""
        return self.metadata.name

    @property
    def health(self) -> HealthStatus:
        """Return the last cached health snapshot."""
        return self._health

    async def health_check(self, timeout: float | None = None) -> HealthStatus:
        """Probe the service health endpoint and cache the result. Never raises.

        Args:
            timeout: Per-probe timeout in seconds, or ``None`` for
                :data:`REPROBE_TIMEOUT`.

        Returns:
            The freshly cached :class:`HealthStatus`. ``NOT_CONFIGURED`` when
            no base URL is set (no network call is made).
        """
        if self._base_url is None:
            self._health = HealthStatus(
                status=HealthState.UNAVAILABLE,
                reason=HealthReason.NOT_CONFIGURED,
                checked_at=datetime.now(UTC),
            )
            return self._health
        url = f"{self._base_url.rstrip('/')}{self.health_path}"
        self._health = await probe_http_health(url, timeout or REPROBE_TIMEOUT, token=self._token)
        return self._health

    # ------------------------------------------------------------------
    # BaseTool operation hook with the availability gate
    # ------------------------------------------------------------------

    async def execute(self, args: ArgsT, emitter: StatusEmitter) -> ToolResult:
        """Take a concurrency permit, run the availability gate, then :meth:`_execute`.

        The permit bounds this tool's total outbound concurrency at
        :attr:`max_concurrency` (see the attribute docstring for why the instance
        scope is the right one), unless :meth:`_permits` names another pool. It is
        taken before the availability check because :meth:`_ensure_available`
        issues its own outbound re-probe, so every outbound call this tool makes
        is covered. A caller that waits
        longer than :attr:`acquire_timeout` gets a failed result and takes no
        permit; every other exit path releases in the ``finally``.

        Soft results (gate messages, per-call failures, informational empty
        results) are returned as ``success=True`` so the agent reads them as
        content. A :class:`ToolError` raised by :meth:`_execute` is a typed
        failure: it becomes ``success=False`` with the error's exact message
        (distinct from a soft result, and without the generic wrapper). Any other
        unexpected exception propagates to :meth:`BaseTool.run`.

        Args:
            args: Validated tool arguments.
            emitter: Status emitter (unused; external tools are status-silent).

        Returns:
            A :class:`ToolResult` wrapping the operation text and any citable
            sources, the soft unavailable message, a typed failure, or the
            at-capacity failure when no permit became available in time.
        """
        self._on_call(args)
        # Acquire sits outside the try/finally on purpose: a timed-out acquire
        # took no permit, so releasing it would corrupt the count. Timing out the
        # wait alone (rather than `async with self._gate` inside the timeout)
        # keeps a cancellation from reaching the tool body.
        permits, limit = self._permits(args)
        try:
            async with asyncio.timeout(self.acquire_timeout):
                await permits.acquire()
        except TimeoutError:
            return ToolResult(
                success=False,
                data="",
                error=(
                    f"{self.metadata.name} is at capacity "
                    f"({limit} concurrent calls); "
                    f"timed out after {self.acquire_timeout}s waiting for a slot"
                ),
            )

        try:
            gate = await self._ensure_available()
            if gate is not None:
                return ToolResult(success=True, data=gate)
            try:
                text, sources = await self._execute(args)
            except ToolError as exc:
                return ToolResult(success=False, data="", error=exc.message)
            return ToolResult(success=True, data=text, sources=sources)
        finally:
            permits.release()

    @abstractmethod
    async def _execute(self, args: ArgsT) -> tuple[str, list[Source]]:
        """Perform the actual operation against the external service.

        Args:
            args: Validated tool arguments.

        Returns:
            A ``(text, sources)`` pair: the textual result for the agent and the
            citable :class:`~golem.agent.research.models.Source` pages the call
            read. Tools that read no citable page return an empty source list.
            Implementations apply the per-call error handling in
            :meth:`_mark_unavailable` and return ``(soft_message, [])`` on known
            failures, recording a source only on a genuine successful read.
        """

    # ------------------------------------------------------------------
    # Availability gate and soft-message helpers
    # ------------------------------------------------------------------

    async def _ensure_available(self) -> str | None:
        """Return ``None`` to proceed, or a soft message to short-circuit.

        If no base URL is configured, short-circuit with the not-configured
        message (no network call), regardless of cached state. Otherwise, if
        health is ``AVAILABLE`` or ``UNKNOWN``, proceed; if ``UNAVAILABLE``,
        re-probe once with :data:`REPROBE_TIMEOUT` and proceed only if it
        recovered.

        Returns:
            ``None`` to proceed, or the soft unavailable message string.
        """
        if self._base_url is None:
            await self.health_check()  # sets NOT_CONFIGURED; makes no network call
            return self._unavailable_message()
        if self._health.status is HealthState.UNAVAILABLE:
            refreshed = await self.health_check(REPROBE_TIMEOUT)
            if refreshed.status is not HealthState.AVAILABLE:
                return self._unavailable_message()
        return None

    def _unavailable_message(self) -> str:
        """Return the soft message shown when the service is unavailable."""
        return f"{self.name} is currently unavailable ({self._reason_phrase()})."

    def _on_call(self, args: ArgsT) -> None:  # noqa: B027 -- an optional hook, not abstract
        """Note a call before its permit and the availability gate.

        For a tool that must know of every call, also one that never reaches
        :meth:`_execute`. Does nothing by default.

        Args:
            args: Validated tool arguments.
        """

    def _permits(self, args: ArgsT) -> tuple[asyncio.Semaphore, int]:
        """Return the permits a call must take from, and how many there are.

        A subclass whose calls do not all share one upstream limit overrides
        this; every other tool has the single :attr:`max_concurrency` pool.

        Args:
            args: Validated tool arguments.

        Returns:
            The semaphore to acquire and its size, for the at-capacity message.
        """
        return self._gate, self.max_concurrency

    def _reason_phrase(self) -> str:
        """Return a short human phrase for the current health reason."""
        if self._health.reason is None:
            return "unavailable"
        return _REASON_PHRASES[self._health.reason]

    def _mark_unavailable(self, reason: HealthReason) -> None:
        """Record an unavailable health snapshot from a real per-call failure.

        Keeps the cached health fresh using live traffic so the next invoke
        gate and the monitor agree.

        Args:
            reason: Why the call failed.
        """
        self._health = HealthStatus(
            status=HealthState.UNAVAILABLE,
            reason=reason,
            checked_at=datetime.now(UTC),
        )
