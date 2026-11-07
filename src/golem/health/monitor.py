"""Background health monitor covering backends and external tools.

One monitor per process probes every backend and external tool on a fixed
interval. Backends are probed through a server-type-aware strategy (see
:mod:`golem.health.probes`) that yields a rich :class:`BackendHealth`
distinguishing DEAD, IDLE, BUSY, and UNKNOWN and, across samples, whether a BUSY
backend is making token progress; the monitor tracks the previous sample and
when each backend last showed progress, for a time-based stall check. Tools
keep the simpler liveness ``HealthStatus``.

The monitor is the source of truth the ``/health`` endpoint, the status page, and
the research admission layer read. Its probing methods never raise, mirroring the
non-fatal startup check they supersede.
"""

import asyncio
import logging
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Final

import httpx

from golem.health.checkable import HealthCheckable
from golem.health.models import HealthReason, HealthState, HealthStatus
from golem.health.probes import (
    BackendHealth,
    BackendProbe,
    BackendState,
    BackendStatusRow,
    ProbeableBackend,
    build_probe,
)

logger = logging.getLogger(__name__)

# Seconds a BUSY backend may go without decode progress before it is considered
# stalled. Defined in time rather than samples so the threshold does not tighten
# when the probe interval shrinks: the former two-sample rule meant ~60s at the
# 30s default but only ~20s at 10s, short enough for a long image encode (which
# does not advance llama-server's decode counter) to read as a stall.
_STALL_SECONDS: Final[float] = 60.0


class HealthMonitor:
    """Periodically probe backends and tools and expose their health.

    Backends are required dependencies and drive the degraded flag; tools are
    optional and never flip it. The monitor never raises from its probing
    methods.

    Args:
        backends: Required remote dependencies (LLM backends), probed via a
            per-``server_type`` strategy.
        tools: Optional remote dependencies (external tools), probed via their
            own ``health_check``.
        interval: Seconds to sleep between periodic probe rounds.
        timeout: Per-probe timeout in seconds.
        probe_factory: Builds a probe strategy for a backend's ``server_type``.
            Defaults to :func:`golem.health.probes.build_probe`; overridable in
            tests to supply a fake strategy.
    """

    def __init__(
        self,
        backends: Sequence[ProbeableBackend],
        tools: Sequence[HealthCheckable],
        *,
        interval: float,
        timeout: float,
        probe_factory: Callable[[str], BackendProbe] = build_probe,
    ) -> None:
        self._backends = list(backends)
        self._tools = list(tools)
        self._backend_by_name = {b.name: b for b in self._backends}
        self._interval = interval
        self._timeout = timeout
        self._probe = {b.name: probe_factory(b.server_type) for b in self._backends}

        # Per-backend probe state.
        self._latest: dict[str, BackendHealth] = {}
        self._previous: dict[str, BackendHealth] = {}
        # Loop-clock time of the last sample that showed progress (or was not
        # BUSY); a stall is measured from here.
        self._progress_at: dict[str, float] = {}
        self._checked_at: dict[str, datetime] = {}
        # Explicit request-path mark-down overrides, cleared by a later
        # successful (non-DEAD) probe.
        self._override: dict[str, HealthReason] = {}

    # -- Probing --------------------------------------------------------------

    async def check_all(self) -> None:
        """Probe every backend and tool concurrently. Never raises.

        Backends are probed via their strategy over a shared client for the
        round; tools via their own ``health_check``. Results are gathered with
        ``return_exceptions=True`` and any exception is logged defensively so one
        bad component cannot break the round.
        """
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            results = await asyncio.gather(
                *(self._probe_backend(backend, client) for backend in self._backends),
                *(tool.health_check(self._timeout) for tool in self._tools),
                return_exceptions=True,
            )
        components: list[ProbeableBackend | HealthCheckable] = [*self._backends, *self._tools]
        for component, result in zip(components, results, strict=True):
            if isinstance(result, BaseException):
                logger.error(
                    "health probe raised unexpectedly",
                    extra={"component": component.name},
                    exc_info=result,
                )

    async def probe_now(self, name: str) -> BackendHealth:
        """Probe one backend on demand, bypassing the periodic cache.

        Used at decision points (the admission layer's timeout classification)
        to get a fresh sample. The result is folded into the backend's sample
        history and stall tracking exactly as a periodic probe would be.

        Args:
            name: The backend to probe.

        Returns:
            The fresh :class:`BackendHealth`.

        Raises:
            KeyError: If ``name`` is not a known backend.
        """
        backend = self._backend_by_name[name]
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            return await self._probe_backend(backend, client)

    async def _probe_backend(
        self, backend: ProbeableBackend, client: httpx.AsyncClient
    ) -> BackendHealth:
        """Run one backend's strategy and record the sample. Never raises."""
        health = await self._probe[backend.name].probe(
            client, backend.health_base_url, self._latest.get(backend.name)
        )
        self._record(backend.name, health)
        return health

    def _record(self, name: str, health: BackendHealth) -> None:
        """Store a new sample, update stall tracking, clear overrides, log transitions."""
        previous = self._latest.get(name)
        if previous is not None:
            self._previous[name] = previous
        self._latest[name] = health
        self._checked_at[name] = datetime.now(UTC)

        # Stall tracking: a progressing BUSY sample or any non-BUSY sample moves
        # the anchor to now; a non-progressing BUSY sample leaves it, so the gap
        # grows. A BUSY sample whose progress is unknown (progressing is None)
        # holds the anchor, seeding it only if none exists yet.
        if health.state is BackendState.BUSY and health.progressing is not True:
            self._progress_at.setdefault(name, health.checked_at)
        else:
            self._progress_at[name] = health.checked_at

        # A successful (non-DEAD) probe restores an explicitly marked-down backend.
        if health.state is not BackendState.DEAD:
            self._override.pop(name, None)

        # Log state transitions only (never per-probe), with an explicit payload
        # (rendered globally via the logging config's ExtraAdder).
        if previous is None or previous.state is not health.state:
            logger.info(
                "backend health transition",
                extra={
                    "backend": name,
                    "from_state": previous.state.value if previous is not None else None,
                    "to_state": health.state.value,
                    "progressing": health.progressing,
                    "stalled": self.is_stalled(name),
                    "requests_running": health.requests_running,
                    "requests_waiting": health.requests_waiting,
                    "probe_latency_ms": health.probe_latency_ms,
                },
            )

    # -- Read model -----------------------------------------------------------

    def is_available(self, name: str) -> bool:
        """Return whether a backend may currently receive calls.

        Available iff the backend has been probed, its last state is not DEAD,
        and no explicit mark-down override is active. IDLE, BUSY, and UNKNOWN are
        all available; the admission layer's slot accounting bounds concurrency.

        Args:
            name: The backend name to check.

        Returns:
            ``True`` if the backend is known, not DEAD, and not marked down.
        """
        latest = self._latest.get(name)
        if latest is None or name in self._override:
            return False
        return latest.state is not BackendState.DEAD

    def is_stalled(self, name: str) -> bool:
        """Return whether a BUSY backend has made no decode progress for the threshold.

        Measured on the probes' loop clock from the last sample that showed
        progress or was not BUSY, so the answer does not depend on how often the
        backend is probed.

        Args:
            name: The backend to check.

        Returns:
            ``True`` if the latest sample is BUSY and at least ``_STALL_SECONDS``
            have passed since progress was last observed.
        """
        latest = self._latest.get(name)
        anchor = self._progress_at.get(name)
        if latest is None or anchor is None or latest.state is not BackendState.BUSY:
            return False
        return latest.checked_at - anchor >= _STALL_SECONDS

    def backend_health(self, name: str) -> BackendHealth | None:
        """Return a backend's latest :class:`BackendHealth`, or ``None`` if unprobed."""
        return self._latest.get(name)

    def mark_unavailable(
        self,
        name: str,
        reason: HealthReason = HealthReason.UNREACHABLE,
    ) -> None:
        """Mark a backend unavailable from the request path until a later probe restores it.

        The admission layer calls this when a live call reveals a backend is
        unreachable. The override makes :meth:`is_available` return ``False``
        until the next successful (non-DEAD) probe clears it. A name that is not a
        known backend is logged and ignored.

        Args:
            name: The backend to mark unavailable.
            reason: Why it is unavailable; defaults to ``UNREACHABLE``.
        """
        if name not in self._backend_by_name:
            logger.warning("mark_unavailable for unknown backend", extra={"component": name})
            return
        self._override[name] = reason

    def is_degraded(self) -> bool:
        """Return whether any required backend is down.

        A backend is down when it has not been probed, its last state is DEAD, or
        an explicit mark-down override is active. IDLE/BUSY/UNKNOWN do not
        degrade. Tool health never affects this.

        Returns:
            ``True`` if any backend is down.
        """
        for backend in self._backends:
            latest = self._latest.get(backend.name)
            down = latest is None or latest.state is BackendState.DEAD
            if down or backend.name in self._override:
                return True
        return False

    def _derived_status(self, name: str) -> HealthStatus:
        """Map a backend's BackendHealth (plus any override) to a HealthStatus.

        Keeps the ``/health`` JSON endpoint stable: backends report AVAILABLE or
        UNAVAILABLE just as before, with the richer occupancy state reserved for
        the status page.
        """
        checked_at = self._checked_at.get(name)
        if name in self._override:
            return HealthStatus(
                status=HealthState.UNAVAILABLE, reason=self._override[name], checked_at=checked_at
            )
        latest = self._latest.get(name)
        if latest is None:
            return HealthStatus()
        if latest.state is BackendState.DEAD:
            return HealthStatus(
                status=HealthState.UNAVAILABLE,
                reason=HealthReason.UNREACHABLE,
                checked_at=checked_at,
            )
        return HealthStatus(
            status=HealthState.AVAILABLE,
            checked_at=checked_at,
            latency_ms=latest.probe_latency_ms,
        )

    def components(self) -> dict[str, HealthStatus]:
        """Return a name-to-HealthStatus map of every backend and tool."""
        return {**self.backend_components(), **self.tool_components()}

    def backend_components(self) -> dict[str, HealthStatus]:
        """Return a name-to-HealthStatus map of the backends (derived from probes)."""
        return {backend.name: self._derived_status(backend.name) for backend in self._backends}

    def tool_components(self) -> dict[str, HealthStatus]:
        """Return a name-to-HealthStatus map of the external tools."""
        return {tool.name: tool.health for tool in self._tools}

    def backend_rows(self) -> dict[str, BackendStatusRow]:
        """Return the rich per-backend view the status page renders.

        Returns:
            A name-to-:class:`BackendStatusRow` map for backends probed at least
            once (bundling the latest health, stall flag, mark-down flag, and
            wall-clock probe time).
        """
        rows: dict[str, BackendStatusRow] = {}
        for backend in self._backends:
            latest = self._latest.get(backend.name)
            if latest is None:
                continue
            rows[backend.name] = BackendStatusRow(
                health=latest,
                stalled=self.is_stalled(backend.name),
                marked_down=backend.name in self._override,
                checked_at=self._checked_at.get(backend.name),
            )
        return rows

    # -- Lifecycle ------------------------------------------------------------

    async def run_periodic(self) -> None:
        """Run :meth:`check_all` on a loop until cancelled.

        The per-iteration guard is a documented broad except so a single failed
        round cannot kill the long-lived task. Exits cleanly on cancellation.
        """
        try:
            while True:
                await asyncio.sleep(self._interval)
                try:
                    await self.check_all()
                except Exception:  # noqa: BLE001 -- the monitor must survive any iteration failure
                    logger.exception("health monitor iteration failed")
        except asyncio.CancelledError:
            logger.info("health monitor stopped")
            raise
