"""Tests for golem.health.probes: the metrics parser and probe strategies.

The parser and probe tests load the real captured ``/metrics`` exposition files
under ``tests/fixtures/metrics/`` (llama-server idle and all-zero captures, and
the vLLM 0.22.1 capture) so the parser is exercised against real text. Where a
BUSY or progressing variant is needed, it is derived from a real capture by
editing only the requests-running or token-counter line, never synthesized from
scratch; each derivation is commented.
"""

import logging
from pathlib import Path

import httpx
import pytest

from golem.health.probes import (
    BackendHealth,
    BackendState,
    GenericProbe,
    LlamaServerProbe,
    VllmProbe,
    build_probe,
    parse_metrics,
)

_FIXTURES = Path(__file__).parent.parent / "fixtures" / "metrics"


def _load(name: str) -> str:
    return (_FIXTURES / name).read_text()


# Real captures (2026-07-24).
LLAMA_IDLE = _load("llama-server-spark-27b-20260724.prom")  # requests_processing 0, nonzero totals
LLAMA_ZERO = _load("llama-server-spark-35b-a3b-20260724.prom")  # fresh server, all zero
VLLM_IDLE = _load("vllm-threadripper-35b-20260724.prom")  # num_requests_running 0.0

# BUSY variants derived from the real idle captures by editing ONLY the
# requests-running line; every other line is the verbatim capture.
LLAMA_BUSY = LLAMA_IDLE.replace("llamacpp:requests_processing 0", "llamacpp:requests_processing 1")
_VLLM_RUNNING_LINE = 'vllm:num_requests_running{engine="0",model_name="qwen3.6-35b-a3b"} 0.0'
VLLM_BUSY = VLLM_IDLE.replace(_VLLM_RUNNING_LINE, _VLLM_RUNNING_LINE.replace(" 0.0", " 1.0"))

# Known values read straight from the captures.
_LLAMA_GEN_TOKENS = 39825.0
_LLAMA_DECODE = 14973.0  # llamacpp:n_decode_total in the 27b idle capture
_LLAMA_THROUGHPUT = 16.7704
_VLLM_GEN_TOKENS = 54789.0


# ---------------------------------------------------------------------------
# Metrics parser (spec section 8, test 1)
# ---------------------------------------------------------------------------


def test_parses_llama_bare_lines() -> None:
    """Pinned llama names extract from real bare (unlabeled) exposition lines."""
    parsed = parse_metrics(
        LLAMA_IDLE,
        [
            "llamacpp:requests_processing",
            "llamacpp:requests_deferred",
            "llamacpp:tokens_predicted_total",
            "llamacpp:predicted_tokens_seconds",
        ],
    )
    assert parsed["llamacpp:requests_processing"] == 0.0
    assert parsed["llamacpp:requests_deferred"] == 0.0
    assert parsed["llamacpp:tokens_predicted_total"] == _LLAMA_GEN_TOKENS
    assert parsed["llamacpp:predicted_tokens_seconds"] == _LLAMA_THROUGHPUT


def test_parses_vllm_labeled_lines() -> None:
    """Pinned vLLM names extract from real labeled exposition lines."""
    parsed = parse_metrics(
        VLLM_IDLE,
        [
            "vllm:num_requests_running",
            "vllm:num_requests_waiting",
            "vllm:generation_tokens_total",
            "vllm:kv_cache_usage_perc",
        ],
    )
    assert parsed["vllm:num_requests_running"] == 0.0
    assert parsed["vllm:num_requests_waiting"] == 0.0
    assert parsed["vllm:generation_tokens_total"] == _VLLM_GEN_TOKENS
    assert parsed["vllm:kv_cache_usage_perc"] == 0.0


def test_exact_name_match_excludes_prefix_collision() -> None:
    """An exact-name pin ignores a longer name that shares its prefix.

    The real vLLM capture already carries both ``num_requests_waiting`` (0.0)
    and the longer ``num_requests_waiting_by_reason``. Two nonzero
    ``by_reason`` variant lines are appended so the exact pin must still read
    its own 0.0 line, not the 5.0 that would leak if matching were by prefix.
    """
    extra = (
        'vllm:num_requests_waiting_by_reason{engine="1",reason="capacity"} 2.0\n'
        'vllm:num_requests_waiting_by_reason{engine="1",reason="deferred"} 3.0\n'
    )
    text = f"{VLLM_IDLE}\n{extra}"
    parsed = parse_metrics(
        text, ["vllm:num_requests_waiting", "vllm:num_requests_waiting_by_reason"]
    )
    assert parsed["vllm:num_requests_waiting"] == 0.0
    # The by_reason variants are summed across all their label sets.
    assert parsed["vllm:num_requests_waiting_by_reason"] == 5.0


def test_label_variant_summing() -> None:
    """Multiple label variants of one pinned name are summed.

    Derived from the real vLLM capture by appending a second-engine variant of
    the running gauge with value 2.0, so the pinned name matches two lines.
    """
    second_engine = 'vllm:num_requests_running{engine="1",model_name="qwen3.6-35b-a3b"} 2.0'
    text = f"{VLLM_IDLE}\n{second_engine}\n"
    parsed = parse_metrics(text, ["vllm:num_requests_running"])
    assert parsed["vllm:num_requests_running"] == 2.0  # 0.0 + 2.0


def test_parses_n_decode_total_from_llama_fixtures() -> None:
    """The n_decode_total progress counter extracts from both real llama captures."""
    idle = parse_metrics(LLAMA_IDLE, ["llamacpp:n_decode_total"])
    zero = parse_metrics(LLAMA_ZERO, ["llamacpp:n_decode_total"])
    assert idle["llamacpp:n_decode_total"] == _LLAMA_DECODE
    assert zero["llamacpp:n_decode_total"] == 0.0


def test_missing_name_is_none() -> None:
    """A pinned name absent from the text maps to None."""
    parsed = parse_metrics(LLAMA_IDLE, ["vllm:num_requests_running"])
    assert parsed["vllm:num_requests_running"] is None


def test_malformed_line_is_skipped() -> None:
    """A malformed value line is skipped and never raises.

    Appends a non-numeric variant of a real llama metric; the genuine 0.0 line
    is still returned.
    """
    text = f"{LLAMA_IDLE}\nllamacpp:requests_processing not_a_number\n"
    parsed = parse_metrics(text, ["llamacpp:requests_processing"])
    assert parsed["llamacpp:requests_processing"] == 0.0


# ---------------------------------------------------------------------------
# Probe strategies (spec section 8, tests 2, 3, 4)
# ---------------------------------------------------------------------------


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


async def test_llama_idle_is_idle() -> None:
    async with _routed_client(metrics=LLAMA_IDLE) as client:
        health = await LlamaServerProbe().probe(client, "http://spark:8080", None)
    assert health.state is BackendState.IDLE
    assert health.requests_running == 0
    assert health.generation_tokens_total == _LLAMA_GEN_TOKENS
    assert health.throughput_tokens_per_s == _LLAMA_THROUGHPUT


async def test_llama_busy_is_busy() -> None:
    async with _routed_client(metrics=LLAMA_BUSY) as client:
        health = await LlamaServerProbe().probe(client, "http://spark:8080", None)
    assert health.state is BackendState.BUSY
    assert health.requests_running == 1
    assert health.progressing is None  # no previous sample


async def test_llama_health_non_200_is_dead() -> None:
    async with _routed_client(health_status=503, metrics=LLAMA_IDLE) as client:
        health = await LlamaServerProbe().probe(client, "http://spark:8080", None)
    assert health.state is BackendState.DEAD
    assert health.requests_running is None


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


async def test_vllm_idle_populates_kv_cache() -> None:
    async with _routed_client(metrics=VLLM_IDLE) as client:
        health = await VllmProbe().probe(client, "http://tr:8000", None)
    assert health.state is BackendState.IDLE
    assert health.requests_running == 0
    assert health.kv_cache_usage == 0.0
    assert health.generation_tokens_total == _VLLM_GEN_TOKENS


async def test_vllm_busy_is_busy() -> None:
    async with _routed_client(metrics=VLLM_BUSY) as client:
        health = await VllmProbe().probe(client, "http://tr:8000", None)
    assert health.state is BackendState.BUSY
    assert health.requests_running == 1


async def test_vllm_absent_gauge_tolerated() -> None:
    """A missing pinned gauge yields None while the rest still classify.

    Derived from the real vLLM capture by dropping the kv-cache gauge line;
    occupancy still classifies IDLE and kv_cache_usage reads None.
    """
    kv_line = 'vllm:kv_cache_usage_perc{engine="0",model_name="qwen3.6-35b-a3b"} 0.0'
    text = VLLM_IDLE.replace(kv_line, "")
    async with _routed_client(metrics=text) as client:
        health = await VllmProbe().probe(client, "http://tr:8000", None)
    assert health.state is BackendState.IDLE
    assert health.kv_cache_usage is None


def _busy_previous(progress: float) -> BackendHealth:
    """A prior BUSY sample carrying a progress counter, for progress deltas."""
    return BackendHealth(
        state=BackendState.BUSY,
        progress_counter=progress,
        probe_latency_ms=1.0,
        checked_at=0.0,
    )


async def test_progressing_false_when_counter_unchanged() -> None:
    # n_decode_total holds at its capture value against a same-valued previous.
    async with _routed_client(metrics=LLAMA_BUSY) as client:
        health = await LlamaServerProbe().probe(
            client, "http://spark:8080", _busy_previous(_LLAMA_DECODE)
        )
    assert health.progressing is False


async def test_progressing_none_when_counter_decreases() -> None:
    # A restart resets counters: a decrease is unknown, not stalled.
    async with _routed_client(metrics=LLAMA_BUSY) as client:
        health = await LlamaServerProbe().probe(
            client, "http://spark:8080", _busy_previous(_LLAMA_DECODE + 1000)
        )
    assert health.progressing is None


async def test_stall_signal_when_both_counters_static() -> None:
    """A genuine stall: both n_decode_total and tokens_predicted_total static
    while busy across two reads -> progressing False (the real stall signal that
    survives the defect-1 fix)."""
    async with _routed_client(metrics=LLAMA_BUSY) as client:
        first = await LlamaServerProbe().probe(client, "http://spark:8080", None)
    async with _routed_client(metrics=LLAMA_BUSY) as client:
        second = await LlamaServerProbe().probe(client, "http://spark:8080", first)
    assert second.state is BackendState.BUSY
    assert second.progressing is False


async def test_progressing_true_when_decode_advances_despite_frozen_tokens() -> None:
    """Defect 1 regression (2026-07-28): llama-server freezes its token aggregates
    mid-generation but advances n_decode_total every decode step. A two-read
    sequence with tokens_predicted_total static and n_decode_total advancing must
    read progressing=True, not a false stall. Fails on current code, which derives
    progress from the frozen token counter.
    """
    async with _routed_client(metrics=LLAMA_BUSY) as client:
        first = await LlamaServerProbe().probe(client, "http://spark:8080", None)
    # Second read during the same generation: n_decode_total advanced, the token
    # aggregate still frozen (edit only the decode line of the real capture).
    second_text = LLAMA_BUSY.replace(
        "llamacpp:n_decode_total 14973", "llamacpp:n_decode_total 15040"
    )
    async with _routed_client(metrics=second_text) as client:
        second = await LlamaServerProbe().probe(client, "http://spark:8080", first)
    assert second.state is BackendState.BUSY
    assert second.progressing is True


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
