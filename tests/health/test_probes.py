"""Tests for golem.health.probes.

Covers the metrics-404 notice, the generic probe, the strategy registry, and the
enrichment each metrics-backed strategy adds on top of occupancy: server-reported
info, window-delta throughput, MTP acceptance, and the vLLM queue/preemption/KV
readings.

Fixtures under ``tests/fixtures/probes/`` are the 2026-11-04 recon captures from
the live fleet (llama-server build dde879b on the Spark, vLLM 0.32.0 on the
Threadripper), trimmed of unread sampler parameters and with the model path
redacted. The ``/metrics`` bodies below are assembled inline: the lines the recon
captured carry its real values, and the occupancy lines use the names pinned in
the probe module.
"""

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import httpx
import pytest

from golem.health.probes import (
    BackendHealth,
    BackendState,
    GenericProbe,
    LlamaServerProbe,
    SlotSample,
    VllmProbe,
    build_probe,
    parse_metric_labels,
)

_FIXTURES = Path(__file__).parent.parent / "fixtures" / "probes"


def _routed_client(
    *, health_status: int = 200, metrics_status: int = 200, metrics: str = ""
) -> httpx.AsyncClient:
    """Build an AsyncClient whose /health and /metrics are mocked."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/health"):
            return httpx.Response(health_status)
        if request.url.path.endswith("/metrics"):
            return httpx.Response(metrics_status, text=metrics)
        return httpx.Response(404)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_llama_metrics_404_is_unknown_with_once_notice(
    caplog: pytest.LogCaptureFixture,
) -> None:
    probe = LlamaServerProbe()
    async with _routed_client(metrics_status=404) as client:
        with caplog.at_level(logging.WARNING, logger="golem.health.probes"):
            first = await probe.probe(client, "http://spark:8080", None)
            second = await probe.probe(client, "http://spark:8080", None)
    assert first.state is BackendState.UNKNOWN
    assert second.state is BackendState.UNKNOWN
    notices = [r for r in caplog.records if "--metrics" in r.getMessage()]
    assert len(notices) == 1  # once per backend, not per probe


async def test_generic_probe_is_unknown_and_never_fetches_metrics() -> None:
    fetched: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        fetched.append(request.url.path)
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        health = await GenericProbe().probe(client, "http://local:9000", None)
    assert health.state is BackendState.UNKNOWN
    assert not any(path.endswith("/metrics") for path in fetched)


async def test_generic_probe_dead_when_liveness_fails() -> None:
    async with _routed_client(health_status=500) as client:
        health = await GenericProbe().probe(client, "http://local:9000", None)
    assert health.state is BackendState.DEAD


# ---------------------------------------------------------------------------
# Registry (spec section 8, test 7: values construct the right strategy)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("server_type", "expected"),
    [
        ("llama-server", LlamaServerProbe),
        ("vllm", VllmProbe),
        ("openai-generic", GenericProbe),
    ],
)
def test_build_probe_selects_strategy(server_type: str, expected: type) -> None:
    assert isinstance(build_probe(server_type), expected)


# ---------------------------------------------------------------------------
# Enrichment helpers
# ---------------------------------------------------------------------------

_Route = tuple[int, str]


def _server(routes: dict[str, _Route]) -> httpx.AsyncClient:
    """Build an AsyncClient answering each path in ``routes``; anything else 404s."""

    def handler(request: httpx.Request) -> httpx.Response:
        status, body = routes.get(request.url.path, (404, ""))
        return httpx.Response(status, text=body)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _llama_props() -> str:
    return (_FIXTURES / "llama-server-props-20261104.json").read_text()


def _llama_slots(*, processing: bool = False, task: int = 30983, decoded: int = 0) -> str:
    """The idle slots capture, optionally rewritten to a processing slot."""
    slots: list[dict[str, Any]] = json.loads(
        (_FIXTURES / "llama-server-slots-idle-20261104.json").read_text()
    )
    slots[0]["is_processing"] = processing
    slots[0]["id_task"] = task
    slots[0]["next_token"][0]["n_decoded"] = decoded
    return json.dumps(slots)


def _llama_metrics(
    *,
    running: int = 0,
    decode: int = 25735,
    draft_tokens: int = 76167,
    accepted: int = 43589,
    drafts: int = 25389,
) -> str:
    """llama-server exposition; the spec_decode and n_tokens_max values are the recon's."""
    return f"""# HELP llamacpp:requests_processing Number of requests processing.
# TYPE llamacpp:requests_processing gauge
llamacpp:requests_processing {running}
llamacpp:requests_deferred 0
llamacpp:n_decode_total {decode}
llamacpp:tokens_predicted_total 5108
llamacpp:predicted_tokens_seconds 16.7704
llamacpp:n_tokens_max 67076
llamacpp:spec_decode_num_draft_tokens_total {draft_tokens}
llamacpp:spec_decode_num_accepted_tokens_total {accepted}
llamacpp:spec_decode_num_drafts_total {drafts}
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{{position="0"}} 18806
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{{position="1"}} 14017
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{{position="2"}} 10766
"""


def _llama_routes(**slots_kwargs: Any) -> dict[str, _Route]:  # noqa: ANN401
    running = 1 if slots_kwargs.get("processing") else 0
    return {
        "/health": (200, '{"status":"ok"}'),
        "/metrics": (200, _llama_metrics(running=running)),
        "/props": (200, _llama_props()),
        "/slots": (200, _llama_slots(**slots_kwargs)),
    }


# The cache_config_info line is the recon capture verbatim.
_VLLM_CACHE_CONFIG = (
    'vllm:cache_config_info{_block_size_resolved="True",block_size="1568",cache_dtype="fp8",'
    'cache_hit_alignment_tokens="None",effective_attention_block_size="1568",'
    'enable_mamba_shared_prefix_checkpoint="False",enable_prefix_caching="True",engine="0",'
    'gpu_memory_utilization="0.92",hash_block_size="None",is_attention_free="False",'
    'kv_cache_dtype_skip_layers="[]",kv_cache_layout="None",'
    'kv_cache_max_concurrency="4.407407407407407",kv_cache_memory_bytes="None",'
    'kv_cache_size_tokens="144421",kv_offloading_backend="native",kv_offloading_size="None",'
    'kv_sharing_fast_prefill="False",mamba_block_size="1568",mamba_cache_dtype="auto",'
    'mamba_cache_mode="align",mamba_page_size_padded="None",mamba_ssm_cache_dtype="float32",'
    'num_cpu_blocks="None",num_gpu_blocks="119",num_gpu_blocks_override="None",'
    'prefix_cache_retention_interval="0",prefix_caching_hash_algo="sha256",'
    'prefix_match_unit="None",replayssm_buffer_len="16",skip_page_size_padded="None",'
    'sliding_window="None",swa_bounded_replay="True",use_kda_recoverssm="False",'
    'use_replayssm="False",user_specified_block_size="False"} 1.0'
)


def _vllm_metrics(
    *,
    running: int = 0,
    generation: float = 54789.0,
    queue_sum: float = 7.657117647046107,
    queue_count: float = 3978.0,
) -> str:
    """vLLM exposition; queue, preemption, sleep, and cache lines are the recon's."""
    labels = 'engine="0",model_name="qwen3.8-27b-uncensored"'
    return f"""vllm:num_requests_running{{{labels}}} {running}.0
vllm:num_requests_waiting{{{labels}}} 0.0
vllm:num_requests_waiting_by_reason{{{labels},reason="capacity"}} 0.0
vllm:kv_cache_usage_perc{{{labels}}} 0.0
vllm:generation_tokens_total{{{labels}}} {generation}
vllm:engine_sleep_state{{{labels},sleep_state="awake"}} 1.0
vllm:num_preemptions_total{{{labels}}} 0.0
vllm:num_preemptions_created{{{labels}}} 1.7935662232853556e+09
vllm:request_queue_time_seconds_count{{{labels}}} {queue_count}
vllm:request_queue_time_seconds_sum{{{labels}}} {queue_sum}
{_VLLM_CACHE_CONFIG}
"""


_VLLM_MODELS = json.dumps(
    {
        "object": "list",
        "data": [
            {
                "id": "qwen3.8-27b-uncensored",
                "object": "model",
                "owned_by": "vllm",
                "max_model_len": 32768,
                "permission": [{"id": "modelperm-9819794aefca2ef2", "object": "model_permission"}],
            }
        ],
    }
)


def _vllm_routes(**metrics_kwargs: Any) -> dict[str, _Route]:  # noqa: ANN401
    return {
        "/health": (200, ""),
        "/metrics": (200, _vllm_metrics(**metrics_kwargs)),
        "/version": (200, '{"version":"0.32.0"}'),
        "/v1/models": (200, _VLLM_MODELS),
    }


def _earlier(seconds: float, **fields: Any) -> BackendHealth:  # noqa: ANN401
    """A previous BUSY sample taken ``seconds`` before now on the loop clock."""
    return BackendHealth(
        state=BackendState.BUSY,
        probe_latency_ms=1.0,
        checked_at=asyncio.get_running_loop().time() - seconds,
        **fields,
    )


# ---------------------------------------------------------------------------
# llama-server enrichment
# ---------------------------------------------------------------------------


async def test_llama_reports_server_info_from_props() -> None:
    async with _server(_llama_routes()) as client:
        health = await LlamaServerProbe().probe(client, "http://spark:8080", None)
    assert health.info is not None
    assert health.info.version == "b1-dde879b"
    assert health.info.model_name == "qwen3.8-27b-uncensored"
    assert health.info.context_tokens == 131072
    assert health.info.slots == 1
    assert health.info.vision is True


async def test_llama_reads_slots_with_list_shaped_next_token() -> None:
    async with _server(_llama_routes(processing=True, task=7, decoded=413)) as client:
        health = await LlamaServerProbe().probe(client, "http://spark:8080", None)
    assert health.slots == (SlotSample(id=0, task_id=7, is_processing=True, n_decoded=413),)


async def test_llama_throughput_is_decoded_delta_for_the_same_request() -> None:
    previous = _earlier(
        10.0, slots=(SlotSample(id=0, task_id=7, is_processing=True, n_decoded=413),)
    )
    async with _server(_llama_routes(processing=True, task=7, decoded=663)) as client:
        health = await LlamaServerProbe().probe(client, "http://spark:8080", previous)
    assert health.throughput_tokens_per_s == pytest.approx(25.0, rel=1e-2)


async def test_llama_throughput_is_none_when_the_request_changed() -> None:
    # Recon run 1: 413 decoded, then 62 on a new request. The window spans two
    # requests, so no honest rate exists.
    previous = _earlier(
        10.0, slots=(SlotSample(id=0, task_id=7, is_processing=True, n_decoded=413),)
    )
    async with _server(_llama_routes(processing=True, task=8, decoded=62)) as client:
        health = await LlamaServerProbe().probe(client, "http://spark:8080", previous)
    assert health.throughput_tokens_per_s is None


async def test_llama_throughput_is_none_when_idle() -> None:
    previous = _earlier(
        10.0, slots=(SlotSample(id=0, task_id=7, is_processing=True, n_decoded=413),)
    )
    async with _server(_llama_routes(processing=False, task=7, decoded=0)) as client:
        health = await LlamaServerProbe().probe(client, "http://spark:8080", previous)
    assert health.state is BackendState.IDLE
    assert health.throughput_tokens_per_s is None  # not the lifetime gauge (16.77)


async def test_llama_reports_lifetime_mtp_acceptance() -> None:
    async with _server(_llama_routes()) as client:
        health = await LlamaServerProbe().probe(client, "http://spark:8080", None)
    # 43589 accepted of 76167 drafted; (25389 steps + 43589 accepted) / 25389 steps.
    assert health.spec_acceptance_rate == pytest.approx(0.5723, abs=1e-4)
    assert health.spec_tokens_per_step == pytest.approx(2.7169, abs=1e-4)
    assert health.peak_sequence_tokens == 67076


async def test_llama_mtp_fields_none_without_speculative_decoding() -> None:
    routes = _llama_routes()
    routes["/metrics"] = (200, _llama_metrics(draft_tokens=0, accepted=0, drafts=0))
    async with _server(routes) as client:
        health = await LlamaServerProbe().probe(client, "http://spark:8080", None)
    assert health.spec_acceptance_rate is None
    assert health.spec_tokens_per_step is None


async def test_llama_info_endpoints_missing_do_not_break_the_probe() -> None:
    routes = _llama_routes()
    del routes["/props"]
    routes["/slots"] = (501, "")  # --no-slots
    async with _server(routes) as client:
        health = await LlamaServerProbe().probe(client, "http://spark:8080", None)
    assert health.state is BackendState.IDLE
    assert health.info is None
    assert health.slots is None


async def test_llama_info_survives_missing_metrics() -> None:
    routes = _llama_routes()
    del routes["/metrics"]
    async with _server(routes) as client:
        health = await LlamaServerProbe().probe(client, "http://spark:8080", None)
    assert health.state is BackendState.UNKNOWN
    assert health.info is not None
    assert health.info.context_tokens == 131072


# ---------------------------------------------------------------------------
# vLLM enrichment
# ---------------------------------------------------------------------------


async def test_vllm_reports_server_info() -> None:
    async with _server(_vllm_routes()) as client:
        health = await VllmProbe().probe(client, "http://tr:8000", None)
    assert health.info is not None
    assert health.info.version == "0.32.0"
    assert health.info.model_name == "qwen3.8-27b-uncensored"
    assert health.info.context_tokens == 32768
    assert health.info.kv_capacity_tokens == 144421
    assert health.info.kv_max_concurrency == pytest.approx(4.4074, abs=1e-4)
    assert health.info.slots is None  # vLLM does not report a slot count


async def test_vllm_throughput_is_generation_delta_while_busy() -> None:
    previous = _earlier(10.0, generation_tokens_total=1000.0)
    async with _server(_vllm_routes(running=1, generation=1500.0)) as client:
        health = await VllmProbe().probe(client, "http://tr:8000", previous)
    assert health.throughput_tokens_per_s == pytest.approx(50.0, rel=1e-2)


async def test_vllm_throughput_is_none_when_idle() -> None:
    previous = _earlier(10.0, generation_tokens_total=1000.0)
    async with _server(_vllm_routes(running=0, generation=1500.0)) as client:
        health = await VllmProbe().probe(client, "http://tr:8000", previous)
    assert health.throughput_tokens_per_s is None


async def test_vllm_throughput_is_none_after_a_counter_reset() -> None:
    previous = _earlier(10.0, generation_tokens_total=90000.0)
    async with _server(_vllm_routes(running=1, generation=1500.0)) as client:
        health = await VllmProbe().probe(client, "http://tr:8000", previous)
    assert health.throughput_tokens_per_s is None


async def test_vllm_queue_time_is_the_window_mean() -> None:
    previous = _earlier(10.0, queue_time_sum_s=7.0, queue_time_count=3970)
    async with _server(_vllm_routes()) as client:
        health = await VllmProbe().probe(client, "http://tr:8000", previous)
    # (7.657117647 - 7.0) seconds over (3978 - 3970) requests.
    assert health.mean_queue_time_s == pytest.approx(0.0821, abs=1e-4)
    assert health.preemptions_total == 0


async def test_vllm_queue_time_is_none_when_no_request_started() -> None:
    previous = _earlier(10.0, queue_time_sum_s=7.657117647046107, queue_time_count=3978)
    async with _server(_vllm_routes()) as client:
        health = await VllmProbe().probe(client, "http://tr:8000", previous)
    assert health.mean_queue_time_s is None


async def test_vllm_info_endpoint_errors_leave_fields_none() -> None:
    routes = _vllm_routes()
    routes["/version"] = (500, "boom")
    routes["/v1/models"] = (200, "not json")
    async with _server(routes) as client:
        health = await VllmProbe().probe(client, "http://tr:8000", None)
    assert health.state is BackendState.IDLE
    assert health.info is not None
    assert health.info.version is None
    assert health.info.context_tokens is None
    assert health.info.kv_capacity_tokens == 144421  # still read from /metrics


# ---------------------------------------------------------------------------
# Label parsing
# ---------------------------------------------------------------------------


def test_parse_metric_labels_reads_an_info_metric() -> None:
    labels = parse_metric_labels(_vllm_metrics(), "vllm:cache_config_info")
    assert labels is not None
    assert labels["kv_cache_size_tokens"] == "144421"
    assert labels["kv_cache_dtype_skip_layers"] == "[]"


def test_parse_metric_labels_absent_metric_is_none() -> None:
    assert parse_metric_labels(_vllm_metrics(), "vllm:no_such_metric") is None


def test_parse_metric_labels_unescapes_quoted_values() -> None:
    text = 'm{a="x\\"y",b="2"} 1.0\n'
    assert parse_metric_labels(text, "m") == {"a": 'x"y', "b": "2"}
