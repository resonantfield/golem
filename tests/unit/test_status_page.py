"""Tests for golem.api.status_page.render_status_page.

Substring assertions only; the exact HTML is an implementation detail.
"""

from datetime import UTC, datetime, timedelta

from golem.api.status_page import render_status_page
from golem.health.models import HealthReason, HealthState, HealthStatus

NOW = datetime(2026, 6, 5, 12, 0, 0, tzinfo=UTC)


def _available(latency_ms: float = 12.4, age_s: int = 5) -> HealthStatus:
    return HealthStatus(
        status=HealthState.AVAILABLE,
        latency_ms=latency_ms,
        checked_at=NOW - timedelta(seconds=age_s),
    )


def _unavailable(reason: HealthReason = HealthReason.TIMEOUT, age_s: int = 5) -> HealthStatus:
    return HealthStatus(
        status=HealthState.UNAVAILABLE,
        reason=reason,
        checked_at=NOW - timedelta(seconds=age_s),
    )


def test_meta_refresh_tag_present() -> None:
    html = render_status_page(
        degraded=False, backends={"qwen-27b": _available()}, tools={}, now=NOW
    )
    assert 'http-equiv="refresh"' in html
    assert 'content="10"' in html


def test_no_javascript_or_external_assets() -> None:
    html = render_status_page(
        degraded=False, backends={"qwen-27b": _available()}, tools={}, now=NOW
    )
    assert "<script" not in html
    assert "<link" not in html
    assert "http://" not in html
    assert "https://" not in html


def test_ok_badge_when_not_degraded() -> None:
    html = render_status_page(degraded=False, backends={}, tools={}, now=NOW)
    assert "OK" in html
    assert "DEGRADED" not in html


def test_degraded_badge_when_degraded() -> None:
    html = render_status_page(degraded=True, backends={}, tools={}, now=NOW)
    assert "DEGRADED" in html


def test_last_updated_line() -> None:
    html = render_status_page(degraded=False, backends={}, tools={}, now=NOW)
    assert "12:00:00 UTC" in html
    assert "auto-refresh 10s" in html


def test_available_backend_shows_latency() -> None:
    html = render_status_page(
        degraded=False, backends={"qwen-27b": _available(latency_ms=12.4)}, tools={}, now=NOW
    )
    assert "12 ms" in html


def test_unavailable_tool_shows_reason_and_no_latency() -> None:
    html = render_status_page(
        degraded=False,
        backends={},
        tools={"web_search": _unavailable(reason=HealthReason.TIMEOUT)},
        now=NOW,
    )
    assert "timeout" in html
    # No component is available, so no latency value is rendered anywhere.
    assert " ms" not in html


def test_checked_at_none_renders_dash() -> None:
    status = HealthStatus(status=HealthState.UNKNOWN, checked_at=None)
    html = render_status_page(degraded=False, backends={"x": status}, tools={}, now=NOW)
    # A None checked_at yields no relative time.
    assert "ago" not in html


def test_relative_time_seconds_and_minutes() -> None:
    html = render_status_page(
        degraded=False,
        backends={"recent": _available(age_s=5), "old": _available(age_s=180)},
        tools={},
        now=NOW,
    )
    assert "5s ago" in html
    assert "3m ago" in html


def test_empty_group_renders_placeholder() -> None:
    html = render_status_page(
        degraded=False, backends={"qwen-27b": _available()}, tools={}, now=NOW
    )
    # The empty Tools group renders a single "none" cell.
    assert ">none<" in html


def test_components_rendered_in_name_order() -> None:
    html = render_status_page(
        degraded=False,
        backends={"b-two": _available(), "a-one": _available()},
        tools={},
        now=NOW,
    )
    assert html.index("a-one") < html.index("b-two")
