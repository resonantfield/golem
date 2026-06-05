"""Server-rendered HTML status page over the health monitor.

A single pure function, :func:`render_status_page`, builds a complete, self-contained
HTML document (inline ``<style>``, no JavaScript, no external assets, no template
engine). It is unit-testable without a monitor or a real clock because all inputs are
passed in.
"""

import html
from datetime import datetime

from golem.health.models import HealthState, HealthStatus

# Seconds in a minute, named to satisfy ruff's magic-value rule.
_MINUTE = 60

# Per-state display text and indicator colour.
_STATE_DISPLAY: dict[HealthState, tuple[str, str]] = {
    HealthState.AVAILABLE: ("available", "#1a7f37"),  # green
    HealthState.UNAVAILABLE: ("unavailable", "#cf222e"),  # red
    HealthState.UNKNOWN: ("unknown", "#6e7781"),  # grey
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
table{border-collapse:collapse;width:100%;max-width:760px;font-size:.9rem}
th,td{text-align:left;padding:.35rem .6rem;border-bottom:1px solid #d0d7de}
th{color:#6e7781;font-weight:600}
td.empty{color:#6e7781}
.dot{font-size:.8rem;vertical-align:middle}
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
    """Render one component as a table row.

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
    """Render a group of components as a table, sorted by name.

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


def render_status_page(
    *,
    degraded: bool,
    backends: dict[str, HealthStatus],
    tools: dict[str, HealthStatus],
    now: datetime,
) -> str:
    """Return a complete HTML document for the status page.

    Args:
        degraded: Whether the system as a whole is degraded (a backend is down).
        backends: Name-to-health map of the backends.
        tools: Name-to-health map of the external tools.
        now: The time the page is rendered at, used for the timestamp and the
            relative last-checked values.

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
        f"{_component_table(backends, now)}"
        "<h2>Tools</h2>"
        f"{_component_table(tools, now)}"
        "</body>"
        "</html>"
    )
