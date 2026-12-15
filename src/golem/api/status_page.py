"""Server-rendered HTML status page over the health monitor and the loaded config.

A single pure function, :func:`render_status_page`, builds a complete, self-contained
HTML document (inline ``<style>``, no JavaScript, no external assets, no template
engine). It is unit-testable without a monitor or a real clock because all inputs are
passed in.

Backends render the rich probe view (state, occupancy, progress/stall, throughput,
KV cache, server-specific engine readings, probe age); external tools render the
simpler liveness view. When a config is passed, the page adds where it was loaded
from, each backend's settings beside what its server reports (flagging any
mismatch), the topologies, and the remaining top-level settings. The comparison
happens here rather than in the monitor so the monitor stays config-blind.

A Tracing section shows the runtime tracing switch, the trace endpoint check and
export health per project, with a plain HTML form button to flip the switch.
"""

import html
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final

from golem.config import BackendConfig, ConfigSource, GolemConfig, TopologyConfig
from golem.health.models import HealthState, HealthStatus
from golem.health.probes import BackendHealth, BackendInfo, BackendState, BackendStatusRow
from golem.tracing import EndpointCheck, ExportStatus, TraceMode, TracingRuntime

# Seconds in a minute and tokens in a "k", named to satisfy ruff's magic-value rule.
_MINUTE = 60
_THOUSAND = 1000

# The page refreshes at half the probe interval, so a new probe result shows
# within half a round of landing. Below this floor the page would mostly
# re-render unchanged data.
_MIN_REFRESH_SECONDS: Final[int] = 2
# The refresh used when no config is loaded yet, and so no probe interval is known.
_DEFAULT_REFRESH_SECONDS: Final[int] = 10

# Config fields that get their own column or section. Every other field is listed
# in the settings line beneath its row (or in the settings table), so a field added
# to the config models later appears on the page without a change here.
_BACKEND_COLUMNS: Final[frozenset[str]] = frozenset(
    {"url", "model_name", "server_type", "max_context_tokens", "slots"}
)
_TOPOLOGY_COLUMNS: Final[frozenset[str]] = frozenset({"display_name", "builder", "role_backends"})
_CONFIG_SECTIONS: Final[frozenset[str]] = frozenset({"backends", "topologies"})

_WARN = "&#9888;"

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
.meta{margin:.1rem 0 1.2rem}
.updated{color:#6e7781;font-size:.85rem;margin:.1rem 0}
h2{font-size:1rem;margin:1.2rem 0 .4rem}
table{border-collapse:collapse;width:100%;max-width:1200px;font-size:.9rem}
th,td{text-align:left;padding:.35rem .6rem;border-bottom:1px solid #d0d7de;vertical-align:top}
th{color:#6e7781;font-weight:600}
td.empty,.muted{color:#6e7781}
tr.main td{border-bottom:0;padding-bottom:.1rem}
tr.settings td{padding-top:0}
.kv{display:flex;flex-wrap:wrap;gap:.3rem 2rem;margin-left:.2rem;padding-left:.7rem;
border-left:2px solid #d0d7de;font-family:ui-monospace,monospace;font-size:.8rem;color:#57606a}
td.nowrap{white-space:nowrap}
.dot{font-size:.8rem;vertical-align:middle}
.warn{color:#9a6700;font-weight:600}
form{margin:0}
button{font:inherit;padding:.2rem .8rem;cursor:pointer}
"""


@dataclass(frozen=True)
class TracingStatus:
    """What the status page shows about tracing, captured at render time.

    Never carries the API key, only whether one was found.

    Args:
        available: Whether a trace endpoint is configured.
        enabled: The runtime switch.
        changed_at: When the switch was flipped at runtime, or ``None`` while
            it holds the golem.yaml value.
        endpoint: The configured OTLP traces URL, or ``None``.
        project: The ad hoc project name.
        eval_project: The eval project name.
        api_key_env: Name of the environment variable the key is read from.
        api_key_present: Whether that variable held a key at startup.
        endpoint_check: Result of the latest endpoint check.
        exports: Export health by project name.
    """

    available: bool
    enabled: bool
    changed_at: datetime | None
    endpoint: str | None
    project: str
    eval_project: str
    api_key_env: str
    api_key_present: bool
    endpoint_check: EndpointCheck
    exports: Mapping[str, ExportStatus]

    @classmethod
    def from_runtime(cls, runtime: TracingRuntime) -> "TracingStatus":
        """Capture the current state of a tracing runtime.

        Args:
            runtime: The process's tracing runtime.

        Returns:
            The snapshot to render.
        """
        exports: dict[str, ExportStatus] = {}
        if runtime.available:
            exports = {
                runtime.project: runtime.export_status(TraceMode.AD_HOC),
                runtime.eval_project: runtime.export_status(TraceMode.EVAL),
            }
        return cls(
            available=runtime.available,
            enabled=runtime.enabled,
            changed_at=runtime.changed_at,
            endpoint=runtime.endpoint,
            project=runtime.project,
            eval_project=runtime.eval_project,
            api_key_env=runtime.api_key_env,
            api_key_present=runtime.api_key_present,
            endpoint_check=runtime.endpoint_check(),
            exports=exports,
        )


def refresh_seconds(health_interval: float) -> int:
    """Return the page's auto-refresh period for a probe interval.

    Args:
        health_interval: Seconds between health probe rounds.

    Returns:
        Half the probe interval in whole seconds, never below two seconds.
    """
    return max(_MIN_REFRESH_SECONDS, int(health_interval / 2))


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


def _timestamp(moment: datetime) -> str:
    """Return an absolute UTC timestamp like ``"2026-11-04 11:58:02 UTC"``."""
    return moment.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _compact_tokens(count: int) -> str:
    """Abbreviate a token count to thousands, e.g. ``144421`` to ``"144k"``."""
    if count < _THOUSAND:
        return str(count)
    return f"{round(count / _THOUSAND)}k"


def _format_value(value: object) -> str:
    """Render one config value the way golem.yaml spells it.

    Args:
        value: A field value from a config model dump.

    Returns:
        YAML-style text: ``true``/``false``, ``null``, and lists in brackets.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, set | frozenset):
        # A set has no order of its own; sort it so the page is stable across runs.
        return "[" + ", ".join(sorted(_format_value(item) for item in value)) + "]"
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_format_value(item) for item in value) + "]"
    if isinstance(value, dict) and not value:
        return "{}"
    return str(value)


def _flatten(data: Mapping[str, object], prefix: str = "") -> list[tuple[str, str]]:
    """Flatten nested config into dotted ``(key, value)`` pairs in field order.

    Dotted keys mirror the nesting in golem.yaml, so each one can be found in the
    file directly.

    Args:
        data: A config model dump, possibly nested.
        prefix: The dotted path of ``data`` within the whole dump.

    Returns:
        One pair per leaf value.
    """
    pairs: list[tuple[str, str]] = []
    for key, value in data.items():
        if isinstance(value, dict) and value:
            pairs.extend(_flatten(value, f"{prefix}{key}."))
        else:
            pairs.append((f"{prefix}{key}", _format_value(value)))
    return pairs


def _group_by_section(pairs: list[tuple[str, str]]) -> list[list[tuple[str, str]]]:
    """Group dotted ``(key, value)`` pairs by the section that holds them.

    A key's section is everything before its last dot, so
    ``limits.supervisor.max_llm_calls`` sits with the other supervisor budgets
    and a top-level key sits with the other top-level keys.

    Args:
        pairs: Dotted pairs in field order.

    Returns:
        The groups in order of each section's first appearance, each keeping
        its pairs in field order.
    """
    groups: dict[str, list[tuple[str, str]]] = {}
    for key, value in pairs:
        groups.setdefault(key.rpartition(".")[0], []).append((key, value))
    return list(groups.values())


def _settings_row(pairs: list[tuple[str, str]], *, span: int) -> str:
    """Render a row's remaining settings as a block beneath it.

    Each section's settings stay together in one box, and the boxes wrap left
    to right, so a long list stays short without splitting a section. A rule on
    the block's left edge ties it to the row above rather than to the column it
    happens to start under.

    Args:
        pairs: The dotted ``(key, value)`` pairs to list.
        span: How many columns the block spans, after an empty first cell.

    Returns:
        An HTML ``<tr>`` string.
    """
    boxes = "".join(
        '<div class="group">'
        + "".join(f"<div>{html.escape(f'{key}: {value}')}</div>" for key, value in group)
        + "</div>"
        for group in _group_by_section(pairs)
    )
    return (
        f'<tr class="settings"><td></td>'
        f'<td colspan="{span}"><div class="kv">{boxes}</div></td></tr>'
    )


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


def _kv_cell(health: BackendHealth) -> str:
    """Render KV-cache use, with the cache's capacity when the server reports it."""
    if health.kv_cache_usage is None:
        return "-"
    cell = f"{health.kv_cache_usage * 100:.0f}%"
    capacity = health.info.kv_capacity_tokens if health.info is not None else None
    if capacity is not None:
        cell += f" of {_compact_tokens(capacity)}"
    return cell


def _engine_cell(health: BackendHealth, window: str) -> str:
    """Render the server-specific readings as lines, or ``"-"`` when there are none.

    llama-server reports MTP acceptance (lifetime) and its peak sequence length;
    vLLM reports the window's mean queue time and lifetime preemptions. Each
    reading names its time span, because the cell sits beside the instantaneous
    state and an idle backend can still show queue time from earlier in the
    window.

    Args:
        health: The backend's latest probe snapshot.
        window: How the probe window is described, e.g. ``"last 10s"``.

    Returns:
        The cell's HTML content.
    """
    items: list[str] = []
    mtp: list[str] = []
    if health.spec_acceptance_rate is not None:
        mtp.append(f"MTP {health.spec_acceptance_rate * 100:.0f}% accepted")
    if health.spec_tokens_per_step is not None:
        mtp.append(f"{health.spec_tokens_per_step:.2f} tok/step")
    if mtp:
        items.append(", ".join(mtp) + " (lifetime)")
    if health.peak_sequence_tokens == 0:
        # llama-server resets its counters on restart, so a zero peak means it has
        # served nothing since; zeros would read as a fault.
        items.append("no requests since restart")
    elif health.peak_sequence_tokens is not None:
        items.append(f"peak seq {health.peak_sequence_tokens:,} tok")
    if health.mean_queue_time_s is not None:
        items.append(f"queue {health.mean_queue_time_s * 1000:.0f} ms ({window})")
    if health.preemptions_total is not None:
        items.append(f"{health.preemptions_total:,} preemptions (lifetime)")
    return "<br>".join(items) if items else "-"


def _backend_row(
    name: str,
    row: BackendStatusRow,
    now: datetime,
    supervisor_backends: frozenset[str],
    window: str,
) -> str:
    """Render one backend as a rich table row.

    Args:
        name: The backend name.
        row: The backend's probe view (health plus stall/mark-down flags).
        now: The reference time for the probe-age cell.
        supervisor_backends: Backends for which a nonzero waiting count is
            flagged (research admits calls to them against its slot pool, so
            they should not queue).
        window: How the probe window is described in the engine cell.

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
        # A queue on a supervisor backend means it got more concurrent calls than
        # it serves: calls from outside one admission pool (a Quick topology on
        # the same backend, which bypasses admission, or another research
        # topology sharing it), more configured slots than the server has, or a
        # double-dispatch.
        waiting += f' <span class="warn">{_WARN}</span>'

    if health.state is BackendState.BUSY:
        progress = "stalled" if row.stalled else ("progressing" if health.progressing else "?")
    else:
        progress = "-"

    if health.throughput_tokens_per_s is not None:
        throughput = f"{health.throughput_tokens_per_s:.1f} tok/s"
    else:
        throughput = "-"
    checked = _relative_time(row.checked_at, now)
    return (
        "<tr>"
        f"<td>{html.escape(name)}</td>"
        f"<td>{state_cell}</td>"
        f"<td>{running}</td>"
        f"<td>{waiting}</td>"
        f"<td>{progress}</td>"
        f"<td>{throughput}</td>"
        f"<td>{_kv_cell(health)}</td>"
        f"<td>{_engine_cell(health, window)}</td>"
        f"<td>{checked}</td>"
        "</tr>"
    )


def _backend_table(
    backends: dict[str, BackendStatusRow],
    now: datetime,
    supervisor_backends: frozenset[str],
    window: str,
) -> str:
    """Render the backend group as a table, sorted by name."""
    header = (
        "<tr><th>Name</th><th>State</th><th>Running</th><th>Waiting</th>"
        "<th>Progress</th><th>Throughput</th><th>KV cache</th><th>Engine</th>"
        "<th>Last checked</th></tr>"
    )
    if not backends:
        body = '<tr><td class="empty" colspan="9">none</td></tr>'
    else:
        body = "".join(
            _backend_row(name, backends[name], now, supervisor_backends, window)
            for name in sorted(backends)
        )
    return f"<table>{header}{body}</table>"


def _yes_no(flag: bool) -> str:
    """Render a boolean as ``"yes"`` or ``"no"``."""
    return "yes" if flag else "no"


def _checked(configured: str, reported: str | None) -> str:
    """Render a configured value, flagged when the server reports a different one.

    Args:
        configured: The value from golem.yaml.
        reported: The server's value, or ``None`` when it reports none.

    Returns:
        The escaped configured value, plus a warning naming the server's value on
        a mismatch. A value the server does not report is never flagged.
    """
    cell = html.escape(configured)
    if reported is not None and reported != configured:
        cell += f'<br><span class="warn">{_WARN} server reports {html.escape(reported)}</span>'
    return cell


def _slots_cell(backend: BackendConfig, info: BackendInfo) -> str:
    """Render configured slots against the server's slot count or KV ceiling.

    llama-server reports its slot count, which must match. vLLM reports none,
    but its KV cache holds only so many full-context requests at once; more
    configured slots than that can force preemption, so that is flagged too.

    Args:
        backend: The backend's configuration.
        info: What the server reports about itself.

    Returns:
        The cell's HTML content.
    """
    reported = str(info.slots) if info.slots is not None else None
    cell = _checked(str(backend.slots), reported)
    if info.kv_max_concurrency is not None:
        ceiling = f"KV ceiling {info.kv_max_concurrency:.1f}"
        hint = 'title="Requests the KV cache holds at once at full context"'
        if backend.slots > info.kv_max_concurrency:
            cell += f'<br><span class="warn" {hint}>{_WARN} {ceiling}</span>'
        else:
            cell += f'<br><span class="muted" {hint}>{ceiling}</span>'
    return cell


def _backend_config_row(name: str, backend: BackendConfig, info: BackendInfo | None) -> str:
    """Render one backend's configuration beside what its server reports.

    Args:
        name: The backend name.
        backend: The backend's configuration.
        info: What the server last reported, or ``None`` before a successful read.

    Returns:
        Two HTML ``<tr>`` strings: the compared fields, then the remaining
        settings beneath them.
    """
    reported = info if info is not None else BackendInfo()
    context = str(reported.context_tokens) if reported.context_tokens is not None else None
    vision = _yes_no(reported.vision) if reported.vision is not None else None
    version = html.escape(reported.version) if reported.version is not None else "-"
    other = {
        key: value for key, value in backend.model_dump().items() if key not in _BACKEND_COLUMNS
    }
    return (
        '<tr class="main">'
        f'<td class="nowrap">{html.escape(name)}</td>'
        f'<td class="nowrap">{html.escape(backend.server_type)}</td>'
        f'<td class="nowrap">{html.escape(backend.url)}</td>'
        f'<td class="nowrap">{_checked(backend.model_name, reported.model_name)}</td>'
        f'<td class="nowrap">{version}</td>'
        f'<td class="nowrap">{_checked(str(backend.max_context_tokens), context)}</td>'
        f'<td class="nowrap">{_slots_cell(backend, reported)}</td>'
        f'<td class="nowrap">{_checked(_yes_no("vision" in backend.capabilities), vision)}</td>'
        "</tr>"
        f"{_settings_row(_flatten(other), span=7)}"
    )


def _backend_config_table(
    configs: dict[str, BackendConfig], rows: dict[str, BackendStatusRow]
) -> str:
    """Render every configured backend, sorted by name, with the server's reported info.

    Args:
        configs: The configured backends.
        rows: The monitor's latest view, the source of each server's reported info.

    Returns:
        An HTML ``<table>`` string.
    """
    header = (
        "<tr><th>Name</th><th>Server</th><th>URL</th><th>Model</th><th>Version</th>"
        "<th>Context</th><th>Slots</th><th>Vision</th></tr>"
    )
    body = "".join(
        _backend_config_row(name, configs[name], rows[name].health.info if name in rows else None)
        for name in sorted(configs)
    )
    return f"<table>{header}{body}</table>"


def _topology_row(name: str, topology: TopologyConfig) -> str:
    """Render one topology's builder and role backends, with its limits beneath.

    Args:
        name: The topology key (requests may use it, or the display name that
            ``/v1/models`` lists as the model id).
        topology: The topology's configuration.

    Returns:
        Two HTML ``<tr>`` strings. Role backends keep their configured order,
        which is priority order for a worker list. The line beneath lists the
        limits and any other settings under their golem.yaml paths.
    """
    roles = "<br>".join(
        html.escape(f"{role}: {ref if isinstance(ref, str) else ', '.join(ref)}")
        for role, ref in topology.role_backends.items()
    )
    other = {
        key: value for key, value in topology.model_dump().items() if key not in _TOPOLOGY_COLUMNS
    }
    return (
        '<tr class="main">'
        f'<td class="nowrap">{html.escape(name)}</td>'
        f"<td>{html.escape(topology.display_name)}</td>"
        f"<td>{html.escape(topology.builder)}</td>"
        f"<td>{roles}</td>"
        "</tr>"
        f"{_settings_row(_flatten(other), span=3)}"
    )


def _topology_table(topologies: dict[str, TopologyConfig]) -> str:
    """Render every configured topology, sorted by name."""
    header = "<tr><th>Name</th><th>Display name</th><th>Builder</th><th>Role backends</th></tr>"
    body = "".join(_topology_row(name, topologies[name]) for name in sorted(topologies))
    return f"<table>{header}{body}</table>"


def _settings_table(config: GolemConfig) -> str:
    """Render the top-level settings that have no section of their own."""
    rest = {
        key: value for key, value in config.model_dump().items() if key not in _CONFIG_SECTIONS
    }
    body = "".join(
        f"<tr><td>{html.escape(key)}</td><td>{html.escape(value)}</td></tr>"
        for key, value in _flatten(rest)
    )
    return f"<table><tr><th>Setting</th><th>Value</th></tr>{body}</table>"


def _provenance_line(source: ConfigSource) -> str:
    """Render where the config was loaded from and when the file last changed."""
    if source.modified_at is None:
        modified = "file not found"
    else:
        modified = f"modified {_timestamp(source.modified_at)}"
    return (
        f'<p class="updated">Config {html.escape(str(source.path))}, {modified}, '
        f"loaded {_timestamp(source.loaded_at)}</p>"
    )


def _config_sections(config: GolemConfig, backends: dict[str, BackendStatusRow]) -> str:
    """Render the backend configuration, topologies, and settings sections."""
    return (
        "<h2>Backend configuration</h2>"
        f"{_backend_config_table(config.backends, backends)}"
        "<h2>Topologies</h2>"
        f"{_topology_table(config.topologies)}"
        "<h2>Settings</h2>"
        f"{_settings_table(config)}"
    )


def _export_cell(status: ExportStatus, now: datetime) -> str:
    """Render one project's export health as a single line of text.

    Args:
        status: The project's export status.
        now: The reference time for relative values.

    Returns:
        Plain (unescaped) text.
    """
    if status.last_result == "never":
        return "never exported"
    return (
        f"last {status.last_result} {_relative_time(status.last_export_at, now)}, "
        f"last success {_relative_time(status.last_success_at, now)}, "
        f"{status.spans_exported} spans exported, "
        f"{status.batches_failed} failed batches, "
        f"{status.attr_chars_exported} attribute characters exported"
    )


def _tracing_section(status: TracingStatus, now: datetime) -> str:
    """Render the Tracing section: state, endpoint, export health and the switch.

    Args:
        status: The tracing snapshot.
        now: The reference time for relative values.

    Returns:
        An ``<h2>`` and a ``<table>``. The switch form is left out when no
        endpoint is configured.
    """
    if status.changed_at is None:
        origin = "golem.yaml default"
    else:
        origin = f"changed at runtime at {_timestamp(status.changed_at)}, reverts on restart"
    state = f"{'ON' if status.enabled else 'OFF'}, {origin}"
    endpoint = (
        status.endpoint
        if status.endpoint is not None
        else "not configured: set observability.tracing.endpoint"
    )
    key = f"{'present' if status.api_key_present else 'absent'} (env {status.api_key_env})"
    check = status.endpoint_check
    if check.outcome == "unchecked":
        check_text = "unchecked"
    else:
        code = f" (HTTP {check.status_code})" if check.status_code is not None else ""
        check_text = f"{check.outcome}{code}, {_relative_time(check.checked_at, now)}"
    rows: list[tuple[str, str]] = [
        ("State", html.escape(state)),
        ("Endpoint", html.escape(endpoint)),
        (
            "Projects",
            html.escape(f"ad hoc: {status.project}, eval: {status.eval_project}"),
        ),
        ("API key", html.escape(key)),
        ("Endpoint check", html.escape(check_text)),
    ]
    rows.extend(
        (f"Export, {html.escape(project)}", html.escape(_export_cell(export, now)))
        for project, export in status.exports.items()
    )
    if status.available:
        action, label = (
            ("/tracing/off", "Turn tracing off")
            if status.enabled
            else ("/tracing/on", "Turn tracing on")
        )
        rows.append(
            (
                "Switch",
                f'<form method="post" action="{action}">'
                f'<button type="submit">{label}</button></form>',
            )
        )
    body = "".join(
        f'<tr><td class="nowrap">{name}</td><td>{value}</td></tr>' for name, value in rows
    )
    return f"<h2>Tracing</h2><table>{body}</table>"


def render_status_page(
    *,
    degraded: bool,
    backends: dict[str, BackendStatusRow],
    tools: dict[str, HealthStatus],
    now: datetime,
    supervisor_backends: frozenset[str] = frozenset(),
    config: GolemConfig | None = None,
    config_source: ConfigSource | None = None,
    tracing: TracingStatus | None = None,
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
        config: The loaded configuration. When given, the page shows the probe
            interval, refreshes at half of it, and adds the configuration
            sections; when ``None``, those sections are omitted.
        config_source: Where ``config`` was loaded from, shown under the header
            when given.
        tracing: The tracing snapshot. When given, a Tracing section follows the
            external tools table.

    Returns:
        A self-contained HTML document string with an inline stylesheet, a meta
        refresh, an overall badge, and per-component tables.
    """
    badge_class, badge_text = ("degraded", "DEGRADED") if degraded else ("ok", "OK")
    stamp = f"Last updated {now.strftime('%H:%M:%S')} UTC"
    if config is None:
        refresh = _DEFAULT_REFRESH_SECONDS
        updated = f"{stamp}, auto-refresh {refresh}s"
        window = "since last probe"
    else:
        refresh = refresh_seconds(config.health_interval)
        updated = f"{stamp}, probes every {config.health_interval:g}s, auto-refresh {refresh}s"
        window = f"last {config.health_interval:g}s"
    provenance = _provenance_line(config_source) if config_source is not None else ""
    config_html = _config_sections(config, backends) if config is not None else ""
    tracing_html = _tracing_section(tracing, now) if tracing is not None else ""
    return (
        "<!DOCTYPE html>"
        '<html lang="en">'
        "<head>"
        '<meta charset="utf-8">'
        f'<meta http-equiv="refresh" content="{refresh}">'
        "<title>Golem status</title>"
        f"<style>{_STYLE}</style>"
        "</head>"
        "<body>"
        f'<header><h1>Golem</h1><span class="badge {badge_class}">{badge_text}</span></header>'
        f'<div class="meta"><p class="updated">{updated}</p>{provenance}</div>'
        "<h2>Backends</h2>"
        f"{_backend_table(backends, now, supervisor_backends, window)}"
        "<h2>External tools</h2>"
        f"{_component_table(tools, now)}"
        f"{tracing_html}"
        f"{config_html}"
        "</body>"
        "</html>"
    )
