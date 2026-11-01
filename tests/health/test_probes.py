"""Tests for golem.health.probes: probe strategies that need no metrics capture.

The parser tests and the IDLE/BUSY/progress probe tests that read captured
``/metrics`` exposition files under ``tests/fixtures/metrics/`` were removed
with that directory. What remains exercises behavior that is independent of any
capture: the metrics-404 notice, the generic probe, and the strategy registry.
"""

import logging

import httpx
import pytest

from golem.health.probes import (
    BackendState,
    GenericProbe,
    LlamaServerProbe,
    VllmProbe,
    build_probe,
)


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
