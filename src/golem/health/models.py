"""Health state models for backends and external tools.

A :class:`HealthStatus` is an immutable snapshot produced by a probe. Each
probe builds a new instance that is assigned wholesale to the component's
``health``, so readers never observe a partially updated state.
"""

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class HealthState(StrEnum):
    """Lifecycle state of a remote dependency.

    Args:
        UNKNOWN: Not yet probed since startup.
        AVAILABLE: Last probe succeeded.
        UNAVAILABLE: Last probe failed.
    """

    UNKNOWN = "unknown"
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"


class HealthReason(StrEnum):
    """Why a component is unavailable. ``None`` is used when available.

    Args:
        UNREACHABLE: Connection refused, DNS failure, or other network error.
        TIMEOUT: The probe exceeded its time budget.
        AUTH: The server rejected the request with 401 or 403.
        NOT_CONFIGURED: No base URL is configured for the component.
        ERROR: Any other non-2xx response or unexpected outcome.
    """

    UNREACHABLE = "unreachable"
    TIMEOUT = "timeout"
    AUTH = "auth"
    NOT_CONFIGURED = "not_configured"
    ERROR = "error"


class HealthStatus(BaseModel):
    """Immutable snapshot of a component's health.

    Args:
        status: The current :class:`HealthState`.
        reason: Why the component is unavailable, or ``None`` when available.
        checked_at: UTC time of the last probe, or ``None`` when never probed.
        latency_ms: Round-trip time of the last successful probe in
            milliseconds, or ``None`` when the last probe did not succeed.
    """

    model_config = ConfigDict(frozen=True)

    status: HealthState = HealthState.UNKNOWN
    reason: HealthReason | None = None
    checked_at: datetime | None = None
    latency_ms: float | None = None
