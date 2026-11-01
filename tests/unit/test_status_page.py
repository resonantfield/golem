"""Tests for golem.api.status_page.render_status_page.

Substring assertions only; the exact HTML is an implementation detail. Backends
are rendered from the rich BackendStatusRow view; tools from HealthStatus.
"""

from datetime import UTC, datetime, timedelta

from golem.api.status_page import render_status_page
from golem.health.models import HealthReason, HealthState, HealthStatus
from golem.health.probes import BackendHealth, BackendState, BackendStatusRow

NOW = datetime(2026, 6, 5, 12, 0, 0, tzinfo=UTC)


def _row(
    state: BackendState = BackendState.IDLE,
    *,
    progressing: bool | None = None,
    running: int | None = None,
    waiting: int | None = None,
    throughput: float | None = None,
    kv: float | None = None,
    stalled: bool = False,
    marked_down: bool = False,
    age_s: int = 5,
) -> BackendStatusRow:
    return BackendStatusRow(
        health=BackendHealth(
            state=state,
            progressing=progressing,
            requests_running=running,
            requests_waiting=waiting,
            throughput_tokens_per_s=throughput,
            kv_cache_usage=kv,
            probe_latency_ms=1.0,
            checked_at=0.0,
        ),
        stalled=stalled,
        marked_down=marked_down,
        checked_at=NOW - timedelta(seconds=age_s),
    )


def _available_tool(latency_ms: float = 12.4, age_s: int = 5) -> HealthStatus:
    return HealthStatus(
        status=HealthState.AVAILABLE,
        latency_ms=latency_ms,
        checked_at=NOW - timedelta(seconds=age_s),
    )


def _unavailable_tool(reason: HealthReason = HealthReason.TIMEOUT, age_s: int = 5) -> HealthStatus:
    return HealthStatus(
        status=HealthState.UNAVAILABLE,
        reason=reason,
        checked_at=NOW - timedelta(seconds=age_s),
    )


# -- generic document structure ----------------------------------------------


def test_meta_refresh_tag_present() -> None:
    html = render_status_page(degraded=False, backends={"qwen-27b": _row()}, tools={}, now=NOW)
    assert 'http-equiv="refresh"' in html
    assert 'content="10"' in html


def test_no_javascript_or_external_assets() -> None:
    html = render_status_page(degraded=False, backends={"qwen-27b": _row()}, tools={}, now=NOW)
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


def test_empty_groups_render_placeholder() -> None:
    html = render_status_page(degraded=False, backends={}, tools={}, now=NOW)
    assert ">none<" in html


# -- tool rendering (HealthStatus) -------------------------------------------


def test_available_tool_shows_latency() -> None:
    html = render_status_page(
        degraded=False,
        backends={},
        tools={"web_search": _available_tool(latency_ms=12.4)},
        now=NOW,
    )
    assert "12 ms" in html


def test_unavailable_tool_shows_reason_and_no_latency() -> None:
    html = render_status_page(
        degraded=False,
        backends={},
        tools={"web_search": _unavailable_tool(reason=HealthReason.TIMEOUT)},
        now=NOW,
    )
    assert "timeout" in html
    assert " ms" not in html


def test_relative_time_seconds_and_minutes() -> None:
    html = render_status_page(
        degraded=False,
        backends={"recent": _row(age_s=5), "old": _row(age_s=180)},
        tools={},
        now=NOW,
    )
    assert "5s ago" in html
    assert "3m ago" in html


def test_backends_rendered_in_name_order() -> None:
    html = render_status_page(
        degraded=False,
        backends={"b-two": _row(), "a-one": _row()},
        tools={},
        now=NOW,
    )
    assert html.index("a-one") < html.index("b-two")


# -- backend rich fields (BackendStatusRow) ----------------------------------


def test_busy_backend_shows_occupancy_and_progress() -> None:
    html = render_status_page(
        degraded=False,
        backends={"qwen-27b": _row(BackendState.BUSY, progressing=True, running=1, waiting=0)},
        tools={},
        now=NOW,
    )
    assert "busy" in html
    assert "progressing" in html


def test_stalled_backend_shows_stalled() -> None:
    html = render_status_page(
        degraded=False,
        backends={"qwen-27b": _row(BackendState.BUSY, progressing=False, running=1, stalled=True)},
        tools={},
        now=NOW,
    )
    assert "stalled" in html


def test_marked_down_backend_annotated() -> None:
    html = render_status_page(
        degraded=True,
        backends={"qwen-27b": _row(BackendState.DEAD, marked_down=True)},
        tools={},
        now=NOW,
    )
    assert "dead" in html
    assert "marked down" in html


def test_vllm_throughput_and_kv_cache_rendered() -> None:
    html = render_status_page(
        degraded=False,
        backends={"tr-35b": _row(BackendState.BUSY, running=2, throughput=41.5, kv=0.37)},
        tools={},
        now=NOW,
    )
    assert "41.5 tok/s" in html
    assert "37%" in html


def test_waiting_on_supervisor_backend_is_flagged() -> None:
    html = render_status_page(
        degraded=False,
        backends={"qwen-27b": _row(BackendState.BUSY, running=1, waiting=1)},
        tools={},
        now=NOW,
        supervisor_backends=frozenset({"qwen-27b"}),
    )
    assert "&#9888;" in html  # warning marker on a queued supervisor


def test_waiting_on_non_supervisor_backend_not_flagged() -> None:
    html = render_status_page(
        degraded=False,
        backends={"tr-35b": _row(BackendState.BUSY, running=8, waiting=2)},
        tools={},
        now=NOW,
        supervisor_backends=frozenset({"qwen-27b"}),
    )
    assert "&#9888;" not in html  # a batching worker legitimately queues
