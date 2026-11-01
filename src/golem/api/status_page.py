"""Server-rendered HTML status page over the health monitor.

A single pure function, :func:`render_status_page`, builds a complete, self-contained
HTML document (inline ``<style>``, no JavaScript, no external assets, no template
engine). It is unit-testable without a monitor or a real clock because all inputs are
passed in.

Backends render the rich probe view (state, occupancy, progress/stall, throughput,
KV cache, probe age); external tools render the simpler liveness view.
"""

import html
from datetime import datetime

from golem.health.models import HealthState, HealthStatus
from golem.health.probes import BackendState, BackendStatusRow

# Seconds in a minute, named to satisfy ruff's magic-value rule.
_MINUTE = 60

# Per-tool-state display text and indicator colour.
_STATE_DISPLAY: dict[HealthState, tuple[str, str]] = {
    HealthState.AVAILABLE: ("available", "#1a7f37"),  # green
    HealthState.UNAVAILABLE: ("unavailable", "#cf222e"),  # red
    HealthState.UNKNOWN: ("unknown", "#6e7781"),  # grey
}

# Per-backend-state display text and indicator colour.
_BACKEND_STATE_DISPLAY: dict[BackendState, tuple[str, str]] = {
    BackendState.IDLE: ("idle", "#1a7f37"),  # green
    BackendState.BUSY: ("busy", "#9a6700"),  # amber
    BackendState.UNKNOWN: ("unknown", "#6e7781"),  # grey
    BackendState.DEAD: ("dead", "#cf222e"),  # red
}

# Inline stylesheet. Deliberately free of the substring "none" so the empty-group
# placeholder cell (">none<") stays unambiguous.
_STYLE = """
body{font-family:system-ui,sans-serif;margin:2rem;color:#1f2328;background:#fff}
header{margin-bottom:.25rem}
h1{display:inline;font-size:1.4rem;margin-right:.5rem}
.badge{display:inline-block;padding:.1rem .55rem;border-radius:.4rem;
color:#fff;font-weight:600;font-size:.85rem;vertical-align:middle}
.badge.ok{background:#1a7f37}
.badge.degraded{background:#cf222e}
.updated{color:#6e7781;font-size:.85rem;margin:.1rem 0 1.2rem}
h2{font-size:1rem;margin:1.2rem 0 .4rem}
table{border-collapse:collapse;width:100%;max-width:960px;font-size:.9rem}
th,td{text-align:left;padding:.35rem .6rem;border-bottom:1px solid #d0d7de}
th{color:#6e7781;font-weight:600}
td.empty{color:#6e7781}
.dot{font-size:.8rem;vertical-align:middle}
.warn{color:#9a6700;font-weight:600}
"""


def _relative_time(checked_at: datetime | None, now: datetime) -> str:
    """Return a short relative time like ``"5s ago"`` or ``"3m ago"``.

    Args:
        checked_at: When the component was last probed, or ``None``.
        now: The reference time the page is rendered at.

    Returns:
        ``"-"`` when ``checked_at`` is ``None``, ``"{n}s ago"`` under a minute,
        otherwise ``"{n}m ago"``.
    """
    if checked_at is None:
        return "-"
    seconds = max(0, int((now - checked_at).total_seconds()))
    if seconds < _MINUTE:
        return f"{seconds}s ago"
    return f"{seconds // _MINUTE}m ago"


def _component_row(name: str, status: HealthStatus, now: datetime) -> str:
    """Render one external tool as a table row.

    Args:
        name: The component name.
        status: The component's health snapshot.
        now: The reference time for relative last-checked.

    Returns:
        An HTML ``<tr>`` string.
    """
    text, colour = _STATE_DISPLAY[status.status]
    is_available = status.status is HealthState.AVAILABLE
    if is_available and status.latency_ms is not None:
        latency = f"{status.latency_ms:.0f} ms"
    else:
        latency = "-"
    reason = status.reason.value if status.reason is not None else "-"
    checked = _relative_time(status.checked_at, now)
    indicator = f'<span class="dot" style="color:{colour}">&#9679;</span> {text}'
    return (
        "<tr>"
        f"<td>{html.escape(name)}</td>"
        f"<td>{indicator}</td>"
        f"<td>{latency}</td>"
        f"<td>{html.escape(reason)}</td>"
        f"<td>{checked}</td>"
        "</tr>"
    )


def _component_table(components: dict[str, HealthStatus], now: datetime) -> str:
    """Render the external-tool group as a table, sorted by name.

    Args:
        components: Name-to-health map for the group.
        now: The reference time for relative last-checked.

    Returns:
        An HTML ``<table>`` string; an empty group yields a single placeholder row.
    """
    header = (
        "<tr><th>Name</th><th>Status</th><th>Latency</th><th>Reason</th><th>Last checked</th></tr>"
    )
    if not components:
        body = '<tr><td class="empty" colspan="5">none</td></tr>'
    else:
        body = "".join(_component_row(name, components[name], now) for name in sorted(components))
    return f"<table>{header}{body}</table>"


def _backend_row(
    name: str, row: BackendStatusRow, now: datetime, supervisor_backends: frozenset[str]
) -> str:
    """Render one backend as a rich table row.

    Args:
        name: The backend name.
        row: The backend's probe view (health plus stall/mark-down flags).
        now: The reference time for the probe-age cell.
        supervisor_backends: Backends for which a nonzero waiting count is
            flagged (a single-slot supervisor should never queue).

    Returns:
        An HTML ``<tr>`` string.
    """
    health = row.health
    text, colour = _BACKEND_STATE_DISPLAY[health.state]
    state_cell = f'<span class="dot" style="color:{colour}">&#9679;</span> {text}'
    if row.marked_down:
        state_cell += " (marked down)"

    running = str(health.requests_running) if health.requests_running is not None else "-"
    waiting = str(health.requests_waiting) if health.requests_waiting is not None else "-"
    if health.requests_waiting and name in supervisor_backends:
        # A queue on the single-slot supervisor means double-dispatch.
        waiting += ' <span class="warn">&#9888;</span>'

    if health.state is BackendState.BUSY:
        progress = "stalled" if row.stalled else ("progressing" if health.progressing else "?")
    else:
        progress = "-"

    if health.throughput_tokens_per_s is not None:
        throughput = f"{health.throughput_tokens_per_s:.1f} tok/s"
    else:
        throughput = "-"
    kv = f"{health.kv_cache_usage * 100:.0f}%" if health.kv_cache_usage is not None else "-"
    checked = _relative_time(row.checked_at, now)
    return (
        "<tr>"
        f"<td>{html.escape(name)}</td>"
        f"<td>{state_cell}</td>"
        f"<td>{running}</td>"
        f"<td>{waiting}</td>"
        f"<td>{progress}</td>"
        f"<td>{throughput}</td>"
        f"<td>{kv}</td>"
        f"<td>{checked}</td>"
        "</tr>"
    )


def _backend_table(
    backends: dict[str, BackendStatusRow], now: datetime, supervisor_backends: frozenset[str]
) -> str:
    """Render the backend group as a table, sorted by name."""
    header = (
        "<tr><th>Name</th><th>State</th><th>Running</th><th>Waiting</th>"
        "<th>Progress</th><th>Throughput</th><th>KV cache</th><th>Last checked</th></tr>"
    )
    if not backends:
        body = '<tr><td class="empty" colspan="8">none</td></tr>'
    else:
        body = "".join(
            _backend_row(name, backends[name], now, supervisor_backends)
            for name in sorted(backends)
        )
    return f"<table>{header}{body}</table>"


def render_status_page(
    *,
    degraded: bool,
    backends: dict[str, BackendStatusRow],
    tools: dict[str, HealthStatus],
    now: datetime,
    supervisor_backends: frozenset[str] = frozenset(),
) -> str:
    """Return a complete HTML document for the status page.

    Args:
        degraded: Whether the system as a whole is degraded (a backend is down).
        backends: Name-to-:class:`BackendStatusRow` map of the backends.
        tools: Name-to-:class:`HealthStatus` map of the external tools.
        now: The time the page is rendered at, used for the timestamp and the
            relative last-checked values.
        supervisor_backends: Backend names for which a nonzero waiting count is
            flagged as anomalous.

    Returns:
        A self-contained HTML document string with an inline stylesheet, a meta
        refresh, an overall badge, and per-component tables.
    """
    badge_class, badge_text = ("degraded", "DEGRADED") if degraded else ("ok", "OK")
    updated = f"Last updated {now.strftime('%H:%M:%S')} UTC, auto-refresh 10s"
    return (
        "<!DOCTYPE html>"
        '<html lang="en">'
        "<head>"
        '<meta charset="utf-8">'
        '<meta http-equiv="refresh" content="10">'
        "<title>Golem status</title>"
        f"<style>{_STYLE}</style>"
        "</head>"
        "<body>"
        f'<header><h1>Golem</h1><span class="badge {badge_class}">{badge_text}</span></header>'
        f'<p class="updated">{updated}</p>'
        "<h2>Backends</h2>"
        f"{_backend_table(backends, now, supervisor_backends)}"
        "<h2>Tools</h2>"
        f"{_component_table(tools, now)}"
        "</body>"
        "</html>"
    )
