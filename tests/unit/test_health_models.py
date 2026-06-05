"""Tests for golem.health.models."""

import pytest
from pydantic import ValidationError

from golem.health.models import HealthReason, HealthState, HealthStatus


def test_default_status_is_unknown() -> None:
    status = HealthStatus()
    assert status.status is HealthState.UNKNOWN
    assert status.reason is None
    assert status.checked_at is None
    assert status.latency_ms is None


def test_status_is_frozen() -> None:
    status = HealthStatus()
    with pytest.raises(ValidationError):
        status.status = HealthState.AVAILABLE  # type: ignore[misc]


def test_reason_values() -> None:
    assert HealthReason.NOT_CONFIGURED.value == "not_configured"
    assert HealthReason.TIMEOUT.value == "timeout"
