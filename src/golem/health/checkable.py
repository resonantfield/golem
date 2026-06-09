"""Health-checkable protocol and the shared HTTP probe.

Both external tools and LLM backends implement :class:`HealthCheckable` and
classify probe results through :func:`probe_http_health`, so the categorization
of a network outcome into a :class:`HealthStatus` lives in exactly one place.
"""

import time
from datetime import UTC, datetime
from typing import Protocol, runtime_checkable

import httpx

from golem.health.models import HealthReason, HealthState, HealthStatus

# HTTP status codes used for classification (named to satisfy ruff's magic-value rule).
_UNAUTHORIZED = 401
_FORBIDDEN = 403


@runtime_checkable
class HealthCheckable(Protocol):
    """A remote dependency whose health can be probed and cached.

    Implementations expose a human-meaningful ``name``, a cached ``health``
    snapshot, and an async ``health_check`` that re-probes and updates it.
    """

    @property
    def name(self) -> str:
        """Human-meaningful component name, e.g. ``"web_search"``."""
        ...

    @property
    def health(self) -> HealthStatus:
        """Return the last cached :class:`HealthStatus`."""
        ...

    async def health_check(self, timeout: float | None = None) -> HealthStatus:
        """Probe the component, update ``health`` in place, and return it.

        Implementations must not raise; every failure maps to a
        :class:`HealthStatus`.

        Args:
            timeout: Per-probe timeout in seconds, or ``None`` for the
                implementation default.

        Returns:
            The freshly assigned :class:`HealthStatus`.
        """
        ...


@runtime_checkable
class SupportsMarkUnavailable(Protocol):
    """A component whose cached health can be invalidated from the request path.

    The admission layer marks a backend unavailable the instant a live call
    reveals it is unreachable, rather than waiting for the next periodic probe.
    The monitor restores the component on its next successful probe. Only
    components that implement this can be marked down out of band; the periodic
    probe remains the only thing that marks them back up.
    """

    def mark_unavailable(self, reason: HealthReason = HealthReason.UNREACHABLE) -> None:
        """Set ``health`` to UNAVAILABLE with the given reason.

        Args:
            reason: Why the component is unavailable.
        """
        ...


async def probe_http_health(
    url: str,
    timeout: float,
    *,
    token: str | None = None,
) -> HealthStatus:
    """GET an HTTP health endpoint and classify the result into a HealthStatus.

    Times the round trip. Returns ``AVAILABLE`` with ``latency_ms`` on a 2xx
    response, otherwise ``UNAVAILABLE`` with a categorized reason. Never raises:
    all httpx failures map to a :class:`HealthStatus`.

    Args:
        url: Full URL of the health endpoint to GET.
        timeout: Request timeout in seconds.
        token: Optional bearer-style token sent as a ``token`` query param.

    Returns:
        A :class:`HealthStatus` describing the probe outcome.
    """
    params = {"token": token} if token is not None else None
    start = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(url, params=params)
    except httpx.TimeoutException:
        # Subclass of RequestError, so catch it first.
        return HealthStatus(
            status=HealthState.UNAVAILABLE,
            reason=HealthReason.TIMEOUT,
            checked_at=datetime.now(UTC),
        )
    except httpx.RequestError:
        return HealthStatus(
            status=HealthState.UNAVAILABLE,
            reason=HealthReason.UNREACHABLE,
            checked_at=datetime.now(UTC),
        )

    checked_at = datetime.now(UTC)
    if resp.is_success:
        latency_ms = (time.perf_counter() - start) * 1000.0
        return HealthStatus(
            status=HealthState.AVAILABLE,
            reason=None,
            checked_at=checked_at,
            latency_ms=latency_ms,
        )
    if resp.status_code in (_UNAUTHORIZED, _FORBIDDEN):
        return HealthStatus(
            status=HealthState.UNAVAILABLE,
            reason=HealthReason.AUTH,
            checked_at=checked_at,
        )
    return HealthStatus(
        status=HealthState.UNAVAILABLE,
        reason=HealthReason.ERROR,
        checked_at=checked_at,
    )
