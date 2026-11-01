"""Health substrate: status models, the checkable protocol, and the monitor."""

from golem.health.checkable import (
    HealthCheckable,
    SupportsMarkUnavailable,
    probe_http_health,
)
from golem.health.models import HealthReason, HealthState, HealthStatus
from golem.health.monitor import HealthMonitor

__all__ = [
    "HealthCheckable",
    "HealthMonitor",
    "HealthReason",
    "HealthState",
    "HealthStatus",
    "SupportsMarkUnavailable",
    "probe_http_health",
]
