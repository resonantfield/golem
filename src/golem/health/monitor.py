"""Background health monitor covering backends and external tools.

One monitor per process probes every registered backend and external tool,
on a fixed interval, and records the latest :class:`HealthStatus` on each
component. Its data is the source of truth for the ``/health`` endpoint.
"""

import asyncio
import logging
from collections.abc import Sequence

from golem.health.checkable import HealthCheckable, SupportsMarkUnavailable
from golem.health.models import HealthReason, HealthState, HealthStatus

logger = logging.getLogger(__name__)


class HealthMonitor:
    """Periodically probe backends and tools and expose their health.

    Backends are required dependencies and drive the degraded flag; tools are
    optional and never flip it. The monitor never raises from its probing
    methods, mirroring the non-fatal startup check it supersedes.

    Args:
        backends: Required remote dependencies (LLM backends).
        tools: Optional remote dependencies (external tools).
        interval: Seconds to sleep between periodic probe rounds.
        timeout: Per-probe timeout in seconds.
    """

    def __init__(
        self,
        backends: Sequence[HealthCheckable],
        tools: Sequence[HealthCheckable],
        *,
        interval: float,
        timeout: float,
    ) -> None:
        self._backends = list(backends)
        self._tools = list(tools)
        self._all = self._backends + self._tools
        self._by_name = {c.name: c for c in self._all}
        self._interval = interval
        self._timeout = timeout

    async def check_all(self) -> None:
        """Probe every backend and tool concurrently. Never raises.

        Each ``health_check`` is expected not to raise, but results are
        gathered with ``return_exceptions=True`` and any exception is logged
        defensively so one bad component cannot break the round.
        """
        results = await asyncio.gather(
            *(c.health_check(self._timeout) for c in self._all),
            return_exceptions=True,
        )
        for component, result in zip(self._all, results, strict=True):
            if isinstance(result, BaseException):
                logger.error(
                    "health probe raised unexpectedly",
                    extra={"component": component.name},
                    exc_info=result,
                )

    async def run_periodic(self) -> None:
        """Run :meth:`check_all` on a loop until cancelled.

        The per-iteration guard is a documented broad except so a single failed
        round cannot kill the long-lived task (the relocation of the M1
        startup-check non-fatal behavior). Exits cleanly on cancellation.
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

    def components(self) -> dict[str, HealthStatus]:
        """Return a name-to-health map of every backend and tool.

        Returns:
            Mapping of component name to its latest :class:`HealthStatus`.
        """
        return {c.name: c.health for c in self._all}

    def backend_components(self) -> dict[str, HealthStatus]:
        """Return a name-to-health map of the backends only.

        Returns:
            Mapping of backend name to its latest :class:`HealthStatus`.
        """
        return {c.name: c.health for c in self._backends}

    def tool_components(self) -> dict[str, HealthStatus]:
        """Return a name-to-health map of the external tools only.

        Returns:
            Mapping of tool name to its latest :class:`HealthStatus`.
        """
        return {c.name: c.health for c in self._tools}

    def is_available(self, name: str) -> bool:
        """Return whether a named component's last probe reported AVAILABLE.

        Used by the admission layer to filter placement candidates to the
        backends currently answering.

        Args:
            name: The component name to check.

        Returns:
            ``True`` if the component is known and ``AVAILABLE``; ``False`` if
            it is unknown to the monitor, unavailable, or not yet probed.
        """
        component = self._by_name.get(name)
        return component is not None and component.health.status is HealthState.AVAILABLE

    def mark_unavailable(
        self,
        name: str,
        reason: HealthReason = HealthReason.UNREACHABLE,
    ) -> None:
        """Invalidate a component's cached health from the request path.

        The admission layer calls this when a live call reveals a backend is
        unreachable, so placement skips it before the next periodic probe. The
        periodic probe restores the component when it answers again. A name the
        monitor does not track, or a component that cannot be marked out of band,
        is logged and ignored.

        Args:
            name: The component to mark unavailable.
            reason: Why it is unavailable; defaults to ``UNREACHABLE``.
        """
        component = self._by_name.get(name)
        if component is None:
            logger.warning("mark_unavailable for unknown component", extra={"component": name})
            return
        if not isinstance(component, SupportsMarkUnavailable):
            logger.warning(
                "component does not support request-path mark-down",
                extra={"component": name},
            )
            return
        component.mark_unavailable(reason)

    def is_degraded(self) -> bool:
        """Return whether any required backend is not available.

        Tool health does not affect this; only backends are required.

        Returns:
            ``True`` if any backend is not ``AVAILABLE`` (unavailable or
            unknown), ``False`` otherwise.
        """
        return any(b.health.status is not HealthState.AVAILABLE for b in self._backends)
