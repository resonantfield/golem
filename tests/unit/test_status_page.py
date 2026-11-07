"""Tests for golem.api.status_page.render_status_page.

Substring assertions only; the exact HTML is an implementation detail. Backends
are rendered from the rich BackendStatusRow view; tools from HealthStatus. The
configuration sections render from a GolemConfig, with each backend's settings
checked against the BackendInfo its server reported. Server values below match
the 2026-11-04 recon of llama-server build dde879b and vLLM 0.32.0.
"""

from datetime import UTC, datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path

from golem.api.status_page import refresh_seconds, render_status_page
from golem.config import (
    BackendConfig,
    ConfigSource,
    GolemConfig,
    ResearchLimits,
    ResearchRoleBudget,
    TopologyConfig,
    TopologyLimits,
)
from golem.health.models import HealthReason, HealthState, HealthStatus
from golem.health.probes import BackendHealth, BackendInfo, BackendState, BackendStatusRow

NOW = datetime(2026, 6, 5, 12, 0, 0, tzinfo=UTC)

_LLAMA_INFO = BackendInfo(
    version="b1-dde879b",
    model_name="qwen3.8-27b-uncensored",
    context_tokens=131072,
    slots=1,
    vision=True,
)
_VLLM_INFO = BackendInfo(
    version="0.32.0",
    model_name="qwen3.8-27b-uncensored",
    context_tokens=32768,
    kv_capacity_tokens=144421,
    kv_max_concurrency=4.407407407407407,
)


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
    info: BackendInfo | None = None,
    extra: dict[str, object] | None = None,
) -> BackendStatusRow:
    return BackendStatusRow(
        health=BackendHealth.model_validate(
            {
                "state": state,
                "progressing": progressing,
                "requests_running": running,
                "requests_waiting": waiting,
                "throughput_tokens_per_s": throughput,
                "kv_cache_usage": kv,
                "probe_latency_ms": 1.0,
                "checked_at": 0.0,
                "info": info,
                **(extra or {}),
            }
        ),
        stalled=stalled,
        marked_down=marked_down,
        checked_at=NOW - timedelta(seconds=age_s),
    )


def _llama_backend(**overrides: object) -> BackendConfig:
    """The Spark supervisor backend as configured on 2026-11-04."""
    fields: dict[str, object] = {
        "url": "http://spark:8080/v1",
        "model_name": "qwen3.8-27b-uncensored",
        "capabilities": ["text", "vision", "reasoning"],
        "server_type": "llama-server",
        "mtp_enabled": True,
        "max_context_tokens": 131072,
        "reasoning_format": "deepseek",
        "slots": 1,
    }
    return BackendConfig.model_validate({**fields, **overrides})


def _vllm_backend(**overrides: object) -> BackendConfig:
    """The Threadripper vLLM backend as configured on 2026-11-04."""
    fields: dict[str, object] = {
        "url": "http://threadripper:8000/v1",
        "model_name": "qwen3.8-27b-uncensored",
        "capabilities": ["text", "reasoning"],
        "server_type": "vllm",
        "max_context_tokens": 32768,
        "slots": 4,
    }
    return BackendConfig.model_validate({**fields, **overrides})


def _quick_topology() -> TopologyConfig:
    return TopologyConfig(
        display_name="Golem Quick",
        builder="react",
        role_backends={"default": "spark"},
        limits=TopologyLimits(max_llm_calls=5),
    )


def _research_topology() -> TopologyConfig:
    return TopologyConfig(
        display_name="Golem Research",
        builder="research",
        role_backends={"supervisor": "spark", "worker": ["tr", "spark"]},
        limits=ResearchLimits(
            supervisor=ResearchRoleBudget(
                max_llm_calls=20, max_tool_calls=0, max_total_tokens=120000
            ),
            worker=ResearchRoleBudget(max_llm_calls=12, max_tool_calls=20, max_total_tokens=32000),
            max_workers=9,
            max_rounds=4,
            max_wall_clock_seconds=600,
            max_call_retries=2,
        ),
    )


def _config(
    backends: dict[str, BackendConfig] | None = None,
    *,
    topologies: dict[str, TopologyConfig] | None = None,
    health_interval: float = 30.0,
) -> GolemConfig:
    return GolemConfig(
        backends=backends if backends is not None else {"spark": _llama_backend()},
        topologies=topologies if topologies is not None else {"quick": _quick_topology()},
        tools_manifest=["golem.tools.calculator.CalculatorTool"],
        project_context_file=None,
        health_interval=health_interval,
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
    # Rendered with a config so backend URLs appear as text. A URL shown as text
    # is fine; anything the browser would fetch is not.
    html = render_status_page(
        degraded=False, backends={"spark": _row()}, tools={}, now=NOW, config=_config()
    )
    assert "http://spark:8080/v1" in html
    assert "<script" not in html
    assert "<link" not in html
    assert "src=" not in html
    assert "href=" not in html
    assert "url(" not in html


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


# -- refresh follows the probe interval ---------------------------------------


def test_refresh_seconds_is_half_the_probe_interval() -> None:
    assert refresh_seconds(30.0) == 15
    assert refresh_seconds(10.0) == 5


def test_refresh_seconds_has_a_two_second_floor() -> None:
    assert refresh_seconds(3.0) == 2
    assert refresh_seconds(1.0) == 2


def test_page_refresh_follows_the_configured_interval() -> None:
    html = render_status_page(
        degraded=False, backends={}, tools={}, now=NOW, config=_config(health_interval=10.0)
    )
    assert 'content="5"' in html
    assert "probes every 10s" in html
    assert "auto-refresh 5s" in html


# -- live engine readings ----------------------------------------------------


def test_llama_engine_readings_rendered() -> None:
    row = _row(
        extra={
            "spec_acceptance_rate": 0.5802,
            "spec_tokens_per_step": 2.7406,
            "peak_sequence_tokens": 67076,
        }
    )
    html = render_status_page(degraded=False, backends={"spark": row}, tools={}, now=NOW)
    assert "MTP 58% accepted" in html
    assert "2.74 tok/step" in html
    assert "peak seq 67,076 tok" in html


def test_vllm_engine_readings_name_their_time_span() -> None:
    # Queue time covers the probe window; preemptions count since the server started.
    row = _row(
        BackendState.BUSY, running=2, extra={"mean_queue_time_s": 0.0821, "preemptions_total": 0}
    )
    html = render_status_page(
        degraded=False,
        backends={"tr": row},
        tools={},
        now=NOW,
        config=_config(health_interval=10.0),
    )
    assert "queue 82 ms (last 10s)" in html
    assert "0 preemptions (lifetime)" in html


def test_queue_window_without_config_names_the_probe() -> None:
    row = _row(extra={"mean_queue_time_s": 0.0821})
    html = render_status_page(degraded=False, backends={"tr": row}, tools={}, now=NOW)
    assert "queue 82 ms (since last probe)" in html


def test_llama_with_no_requests_since_restart_says_so() -> None:
    # llama-server resets its counters on restart: a zero peak means nothing served yet.
    row = _row(extra={"peak_sequence_tokens": 0})
    html = render_status_page(degraded=False, backends={"spark": row}, tools={}, now=NOW)
    assert "no requests since restart" in html
    assert "peak seq 0" not in html


def test_kv_cache_shows_capacity_when_reported() -> None:
    row = _row(BackendState.BUSY, running=2, kv=0.37, info=_VLLM_INFO)
    html = render_status_page(degraded=False, backends={"tr": row}, tools={}, now=NOW)
    assert "37% of 144k" in html


# -- configuration provenance ------------------------------------------------


def test_page_without_config_omits_config_sections() -> None:
    html = render_status_page(degraded=False, backends={}, tools={}, now=NOW)
    assert "Topologies" not in html
    assert "Backend configuration" not in html


def test_config_provenance_line() -> None:
    source = ConfigSource(
        path=Path("/app/golem.yaml"),
        modified_at=datetime(2026, 6, 5, 11, 58, 2, tzinfo=UTC),
        loaded_at=datetime(2026, 6, 5, 11, 59, 0, tzinfo=UTC),
    )
    html = render_status_page(
        degraded=False, backends={}, tools={}, now=NOW, config=_config(), config_source=source
    )
    assert "/app/golem.yaml" in html
    assert "modified 2026-06-05 11:58:02 UTC" in html
    assert "loaded 2026-06-05 11:59:00 UTC" in html


def test_config_provenance_for_a_missing_file() -> None:
    source = ConfigSource(
        path=Path("/app/golem.yaml"),
        modified_at=None,
        loaded_at=datetime(2026, 6, 5, 11, 59, 0, tzinfo=UTC),
    )
    html = render_status_page(
        degraded=False, backends={}, tools={}, now=NOW, config=_config(), config_source=source
    )
    assert "file not found" in html


# -- backend configuration against what the server reports -------------------


def test_backend_config_matching_server_is_not_flagged() -> None:
    html = render_status_page(
        degraded=False,
        backends={"spark": _row(info=_LLAMA_INFO)},
        tools={},
        now=NOW,
        config=_config(),
    )
    assert "Backend configuration" in html
    assert "http://spark:8080/v1" in html
    assert "b1-dde879b" in html
    assert "131072" in html
    assert "&#9888;" not in html


def test_context_mismatch_is_flagged() -> None:
    info = _LLAMA_INFO.model_copy(update={"context_tokens": 32768})
    html = render_status_page(
        degraded=False, backends={"spark": _row(info=info)}, tools={}, now=NOW, config=_config()
    )
    assert "&#9888; server reports 32768" in html


def test_model_mismatch_is_flagged() -> None:
    info = _LLAMA_INFO.model_copy(update={"model_name": "qwen3.6-27b"})
    html = render_status_page(
        degraded=False, backends={"spark": _row(info=info)}, tools={}, now=NOW, config=_config()
    )
    assert "&#9888; server reports qwen3.6-27b" in html


def test_slot_mismatch_is_flagged() -> None:
    info = _LLAMA_INFO.model_copy(update={"slots": 2})
    html = render_status_page(
        degraded=False, backends={"spark": _row(info=info)}, tools={}, now=NOW, config=_config()
    )
    assert "&#9888; server reports 2" in html


def test_vision_mismatch_is_flagged() -> None:
    info = _LLAMA_INFO.model_copy(update={"vision": False})
    html = render_status_page(
        degraded=False, backends={"spark": _row(info=info)}, tools={}, now=NOW, config=_config()
    )
    assert "&#9888; server reports no" in html


def test_vllm_slots_within_kv_ceiling_not_flagged() -> None:
    html = render_status_page(
        degraded=False,
        backends={"tr": _row(info=_VLLM_INFO)},
        tools={},
        now=NOW,
        config=_config({"tr": _vllm_backend()}),
    )
    assert "0.32.0" in html
    assert "KV ceiling 4.4" in html
    assert "&#9888;" not in html


def test_vllm_slots_over_kv_ceiling_flagged() -> None:
    html = render_status_page(
        degraded=False,
        backends={"tr": _row(info=_VLLM_INFO)},
        tools={},
        now=NOW,
        config=_config({"tr": _vllm_backend(slots=8)}),
    )
    assert "&#9888; KV ceiling 4.4" in html


def test_unreported_fields_are_not_flagged() -> None:
    # A dead backend reports nothing; its configured values still show, unflagged.
    html = render_status_page(
        degraded=True,
        backends={"spark": _row(BackendState.DEAD)},
        tools={},
        now=NOW,
        config=_config(),
    )
    assert "qwen3.8-27b-uncensored" in html
    assert "&#9888;" not in html


def test_unprobed_backend_still_listed_in_config() -> None:
    html = render_status_page(degraded=False, backends={}, tools={}, now=NOW, config=_config())
    assert "http://spark:8080/v1" in html


def test_other_backend_settings_listed() -> None:
    html = render_status_page(degraded=False, backends={}, tools={}, now=NOW, config=_config())
    assert "mtp_enabled: true" in html
    assert "reasoning_format: deepseek" in html
    assert "capabilities: [reasoning, text, vision]" in html  # a set, so sorted
    assert "llm_request_timeout_seconds: 900.0" in html
    assert "thinking_off_kwargs.enable_thinking: false" in html


def test_config_values_are_html_escaped() -> None:
    config = _config({"spark": _llama_backend(model_name="<b>odd</b>")})
    html = render_status_page(degraded=False, backends={}, tools={}, now=NOW, config=config)
    assert "<b>odd</b>" not in html
    assert "&lt;b&gt;odd&lt;/b&gt;" in html


# -- topologies and top-level settings ---------------------------------------


def test_topologies_table_lists_builder_roles_and_limits() -> None:
    config = _config(
        {"spark": _llama_backend(), "tr": _vllm_backend()},
        topologies={"quick": _quick_topology(), "research": _research_topology()},
    )
    html = render_status_page(degraded=False, backends={}, tools={}, now=NOW, config=config)
    assert "Topologies" in html
    assert "Golem Research" in html
    assert "supervisor: spark" in html
    assert "worker: tr, spark" in html  # priority order kept, not sorted
    assert "supervisor.max_llm_calls: 20" in html
    assert "finalize.max_tokens: 8192" in html
    assert "max_llm_calls: 5" in html  # the react topology's flat limits
    assert "stream_thinking: true" in html


def test_settings_table_lists_top_level_config() -> None:
    html = render_status_page(
        degraded=False, backends={}, tools={}, now=NOW, config=_config(health_interval=10.0)
    )
    assert "<td>health_interval</td><td>10.0</td>" in html
    assert "<td>server.port</td><td>8100</td>" in html
    assert "<td>tools_manifest</td><td>[golem.tools.calculator.CalculatorTool]</td>" in html
    assert "<td>project_context_file</td><td>null</td>" in html


# -- tool section heading ----------------------------------------------------


def test_tool_section_is_headed_external_tools() -> None:
    html = render_status_page(
        degraded=False, backends={}, tools={"web_search": _available_tool()}, now=NOW
    )
    assert "<h2>External tools</h2>" in html
    assert "<h2>Tools</h2>" not in html


# -- settings lines are grouped by section -----------------------------------


class _GroupCollector(HTMLParser):
    """Collect the text lines of each settings group, in page order."""

    def __init__(self) -> None:
        super().__init__()
        self.groups: list[list[str]] = []
        self._depth = 0  # div nesting depth inside the current group; 0 when outside

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "div":
            return
        if self._depth:
            self._depth += 1
        elif ("class", "group") in attrs:
            self.groups.append([])
            self._depth = 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "div" and self._depth:
            self._depth -= 1

    def handle_data(self, data: str) -> None:
        if self._depth > 1:
            self.groups[-1].append(data)


def _settings_groups(html: str) -> list[list[str]]:
    collector = _GroupCollector()
    collector.feed(html)
    return collector.groups


def _group_with(groups: list[list[str]], line: str) -> list[str]:
    matches = [group for group in groups if line in group]
    assert len(matches) == 1, f"{line!r} should be in exactly one group: {groups}"
    return matches[0]


def test_research_limits_are_grouped_by_section() -> None:
    config = _config(
        {"spark": _llama_backend(), "tr": _vllm_backend()},
        topologies={"research": _research_topology()},
    )
    groups = _settings_groups(
        render_status_page(degraded=False, backends={}, tools={}, now=NOW, config=config)
    )
    supervisor = _group_with(groups, "limits.supervisor.max_llm_calls: 20")
    assert supervisor == [
        "limits.supervisor.max_llm_calls: 20",
        "limits.supervisor.max_tool_calls: 0",
        "limits.supervisor.max_total_tokens: 120000",
    ]
    finalize = _group_with(groups, "limits.finalize.max_tokens: 8192")
    assert len(finalize) == 7
    assert all(line.startswith("limits.finalize.") for line in finalize)
    run_caps = _group_with(groups, "limits.max_workers: 9")
    assert "limits.max_rounds: 4" in run_caps
    assert not any(".supervisor." in line or ".finalize." in line for line in run_caps)
    assert _group_with(groups, "stream_thinking: true") == ["stream_thinking: true"]


def test_quick_limits_are_one_group_apart_from_top_level_settings() -> None:
    groups = _settings_groups(
        render_status_page(degraded=False, backends={}, tools={}, now=NOW, config=_config())
    )
    assert _group_with(groups, "limits.max_total_tokens: 50000") == [
        "limits.max_llm_calls: 5",
        "limits.max_tool_calls: 20",
        "limits.max_total_tokens: 50000",
        "limits.max_wall_clock_seconds: 120",
    ]


def test_backend_settings_are_grouped_by_section() -> None:
    groups = _settings_groups(
        render_status_page(degraded=False, backends={}, tools={}, now=NOW, config=_config())
    )
    assert _group_with(groups, "thinking_off_kwargs.enable_thinking: false") == [
        "thinking_off_kwargs.enable_thinking: false"
    ]
    top_level = _group_with(groups, "mtp_enabled: true")
    assert "reasoning_format: deepseek" in top_level
    assert "llm_request_timeout_seconds: 900.0" in top_level
