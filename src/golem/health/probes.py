"""Server-type-aware backend health probes.

The monitor probes each backend through a strategy chosen by its
``server_type``. Every strategy first checks liveness (``GET {base}/health``);
a dead backend short-circuits to :attr:`BackendState.DEAD`. The metrics-backed
strategies (llama-server, vLLM) then read the server's native Prometheus
``/metrics`` to distinguish IDLE, BUSY, and UNKNOWN occupancy and, across two
samples, whether a BUSY backend is making token progress. The generic strategy
is liveness only.

All metric names are pinned from live captures of the actual fleet (llama-server
on the Spark, vLLM 0.22.1 on the Threadripper) taken 2026-07-24. They drift
across server versions, so they live in one constant per strategy with the
capture date. The admission layer consumes only ``BackendHealth.state`` and
``progressing``; every other field is for the status page and transition logs.
"""

import asyncio
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Protocol, runtime_checkable

import httpx
from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)

# Leading token of a Prometheus sample line, up to a label block or whitespace.
_METRIC_NAME_RE = re.compile(r"[^\s{]+")


class BackendState(StrEnum):
    """Occupancy state of a backend derived from a probe.

    Attributes:
        DEAD: Liveness failed (connect error or ``/health`` non-200).
        IDLE: Alive with zero requests in flight.
        BUSY: Alive with at least one request in flight.
        UNKNOWN: Alive, but occupancy is not determinable (no metrics).
    """

    DEAD = "dead"
    IDLE = "idle"
    BUSY = "busy"
    UNKNOWN = "unknown"


class BackendHealth(BaseModel):
    """Immutable snapshot of one backend probe.

    The admission layer reads ``state`` and ``progressing`` only; the remaining
    fields exist for the status page and transition logs.

    Args:
        state: The derived occupancy state.
        progressing: For a BUSY backend, whether the progress counter advanced
            since the previous sample; ``None`` when not BUSY or not determinable.
        requests_running: Requests in flight, or ``None`` when metrics are absent.
        requests_waiting: Requests queued, or ``None`` when metrics are absent.
        progress_counter: The monotonic engine-activity counter used for
            progressing/stall deltas, or ``None`` when metrics are absent. Which
            metric this is is server-type-specific (llama-server: decode calls;
            vLLM: generation tokens), so it is not comparable across server types.
        generation_tokens_total: The raw cumulative generation-token counter,
            informational only, or ``None`` when metrics are absent. On
            llama-server this freezes mid-generation and must not drive progress.
        throughput_tokens_per_s: Informational decode throughput, or ``None``.
        kv_cache_usage: KV-cache utilization in ``0..1`` (vLLM only), or ``None``.
        probe_latency_ms: Round-trip of the liveness probe in milliseconds.
        checked_at: Loop-clock timestamp (``loop.time()``) the probe completed at.
    """

    model_config = ConfigDict(frozen=True)

    state: BackendState
    progressing: bool | None = None
    requests_running: int | None = None
    requests_waiting: int | None = None
    progress_counter: float | None = None
    generation_tokens_total: float | None = None
    throughput_tokens_per_s: float | None = None
    kv_cache_usage: float | None = None
    probe_latency_ms: float
    checked_at: float


class BackendStatusRow(BaseModel):
    """A backend's health enriched with monitor-derived flags for the status page.

    Args:
        health: The latest probe snapshot.
        stalled: Whether the monitor's stall counter has reached its threshold.
        marked_down: Whether an explicit request-path mark-down override is active.
        checked_at: Wall-clock time of the last probe (for the "probe age" cell),
            or ``None`` before the first probe.
    """

    model_config = ConfigDict(frozen=True)

    health: BackendHealth
    stalled: bool
    marked_down: bool
    checked_at: datetime | None = None


@runtime_checkable
class ProbeableBackend(Protocol):
    """A backend the monitor can probe: it exposes what strategy dispatch needs."""

    @property
    def name(self) -> str:
        """Backend identifier as configured in golem.yaml."""
        ...

    @property
    def server_type(self) -> str:
        """The backend's server type, selecting its probe strategy."""
        ...

    @property
    def health_base_url(self) -> str:
        """Base URL with any ``/v1`` suffix stripped, for ``/health`` and ``/metrics``."""
        ...


def parse_metrics(text: str, names: Sequence[str]) -> dict[str, float | None]:
    """Extract pinned metric values from Prometheus exposition text.

    For each requested name, matches only sample lines whose metric name equals
    the pin exactly (ignoring any ``{label,...}`` block, so ``vllm:num_requests_
    waiting`` does not match ``vllm:num_requests_waiting_by_reason``). The value
    is the final whitespace-separated field; multiple label variants of one name
    are summed. A name with no matching line maps to ``None``. Comment lines and
    malformed lines are skipped; this never raises.

    Args:
        text: The raw ``/metrics`` response body.
        names: The metric names to extract.

    Returns:
        A mapping of every requested name to its summed value, or ``None`` when
        the name did not appear.
    """
    wanted = set(names)
    sums: dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _METRIC_NAME_RE.match(line)
        if match is None:
            continue
        name = match.group(0)
        if name not in wanted:
            continue
        parts = line.rsplit(maxsplit=1)
        if len(parts) != 2:  # a name with no value field
            continue  # malformed: skip, never raise
        try:
            value = float(parts[1])
        except ValueError:
            continue  # malformed value: skip, never raise
        sums[name] = sums.get(name, 0.0) + value
    return {name: sums.get(name) for name in wanted}


@dataclass(frozen=True)
class _MetricNames:
    """The pinned metric names one metrics-backed strategy reads."""

    running: str
    waiting: str
    progress_counter: str
    generation_tokens: str | None = None
    throughput: str | None = None
    kv_cache: str | None = None

    def all(self) -> list[str]:
        """Return every configured metric name (dropping unset optionals)."""
        names = [self.running, self.waiting, self.progress_counter]
        names += [
            n for n in (self.generation_tokens, self.throughput, self.kv_cache) if n is not None
        ]
        return names


def _as_int(value: float | None) -> int | None:
    """Coerce a parsed metric value to an int, preserving ``None``."""
    return None if value is None else int(value)


def _progress(current: float | None, previous: "BackendHealth | None") -> bool | None:
    """Return whether the progress counter advanced since the previous sample.

    Args:
        current: This sample's ``progress_counter``.
        previous: The prior sample, or ``None`` on the first probe.

    Returns:
        ``True`` if the counter grew, ``False`` if it held steady, and ``None``
        when it cannot be determined: no previous sample, a missing counter, or a
        decrease (a server restart resets counters, so a drop is unknown, not
        stalled).
    """
    if previous is None or previous.progress_counter is None or current is None:
        return None
    prior = previous.progress_counter
    if current > prior:
        return True
    if current < prior:
        return None
    return False


@runtime_checkable
class BackendProbe(Protocol):
    """A per-server-type health-probe strategy."""

    async def probe(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        previous: BackendHealth | None,
    ) -> BackendHealth:
        """Probe ``base_url`` and return a fresh :class:`BackendHealth`.

        Args:
            client: An HTTP client (its timeout bounds the probe).
            base_url: The backend base URL with any ``/v1`` suffix already
                stripped, so ``{base_url}/health`` and ``{base_url}/metrics``
                resolve.
            previous: The prior sample for this backend, for progress deltas.

        Returns:
            The classified :class:`BackendHealth`. Never raises.
        """
        ...


async def _safe_get(client: httpx.AsyncClient, url: str) -> httpx.Response | None:
    """GET ``url``, returning ``None`` on any transport error (never raises)."""
    try:
        return await client.get(url)
    except httpx.RequestError:
        return None


class _MetricsProbe:
    """Shared liveness-then-metrics flow for the metrics-backed strategies."""

    _names: _MetricNames

    def __init__(self) -> None:
        # Base URLs already warned about missing metrics, so the notice fires
        # once per backend rather than every probe round.
        self._notified: set[str] = set()

    async def probe(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        previous: BackendHealth | None,
    ) -> BackendHealth:
        """Check liveness, then read metrics to classify occupancy and progress."""
        checked_at = asyncio.get_running_loop().time()
        start = time.perf_counter()
        health = await _safe_get(client, f"{base_url}/health")
        latency_ms = (time.perf_counter() - start) * 1000.0
        if health is None or not health.is_success:
            return BackendHealth(
                state=BackendState.DEAD, probe_latency_ms=latency_ms, checked_at=checked_at
            )

        metrics = await _safe_get(client, f"{base_url}/metrics")
        if metrics is None or not metrics.is_success:
            self._on_metrics_missing(base_url)
            return BackendHealth(
                state=BackendState.UNKNOWN, probe_latency_ms=latency_ms, checked_at=checked_at
            )

        parsed = parse_metrics(metrics.text, self._names.all())
        running = _as_int(parsed[self._names.running])
        waiting = _as_int(parsed[self._names.waiting])
        progress = parsed[self._names.progress_counter]
        generation = (
            parsed[self._names.generation_tokens] if self._names.generation_tokens else None
        )
        throughput = parsed[self._names.throughput] if self._names.throughput else None
        kv_cache = parsed[self._names.kv_cache] if self._names.kv_cache else None

        if running is None:
            state = BackendState.UNKNOWN
            progressing: bool | None = None
        elif running == 0:
            state = BackendState.IDLE
            progressing = None
        else:
            state = BackendState.BUSY
            progressing = _progress(progress, previous)

        return BackendHealth(
            state=state,
            progressing=progressing,
            requests_running=running,
            requests_waiting=waiting,
            progress_counter=progress,
            generation_tokens_total=generation,
            throughput_tokens_per_s=throughput,
            kv_cache_usage=kv_cache,
            probe_latency_ms=latency_ms,
            checked_at=checked_at,
        )

    def _on_metrics_missing(self, base_url: str) -> None:
        """Hook for a once-per-backend notice when ``/metrics`` is unavailable."""


# llama-server /metrics names, pinned from a live capture 2026-07-24. Requires
# the server to be launched with --metrics; without it /metrics 404s and the
# backend reads UNKNOWN.
#
# Progress is read from n_decode_total, not the token aggregates: llama-server
# updates tokens_predicted_total (and the throughput gauges) only at request
# completion, so they read static during an active generation. A two-read
# experiment on 2026-07-28 confirmed tokens_predicted_total frozen at 5108 while
# n_decode_total advanced 1963 -> 2020 mid-generation. n_decode_total advances
# every decode step, so it is the true engine-activity counter for stall deltas;
# tokens_predicted_total is kept as generation_tokens_total (informational).
_LLAMA_NAMES = _MetricNames(
    running="llamacpp:requests_processing",
    waiting="llamacpp:requests_deferred",
    progress_counter="llamacpp:n_decode_total",
    generation_tokens="llamacpp:tokens_predicted_total",
    throughput="llamacpp:predicted_tokens_seconds",
)

# vLLM 0.22.1 /metrics names, pinned from a live capture 2026-07-24. Names drift
# across versions (0.22.1 uses kv_cache_usage_perc, not the older
# gpu_cache_usage_perc); keep them here with the capture date. vLLM updates
# generation_tokens_total continuously, so it doubles as the progress counter
# and the informational token total.
_VLLM_NAMES = _MetricNames(
    running="vllm:num_requests_running",
    waiting="vllm:num_requests_waiting",
    progress_counter="vllm:generation_tokens_total",
    generation_tokens="vllm:generation_tokens_total",
    kv_cache="vllm:kv_cache_usage_perc",
)


class LlamaServerProbe(_MetricsProbe):
    """Probe strategy for a llama-server backend (``server_type: llama-server``)."""

    _names = _LLAMA_NAMES

    def _on_metrics_missing(self, base_url: str) -> None:
        """Log a once-per-backend notice suggesting the ``--metrics`` flag."""
        if base_url in self._notified:
            return
        self._notified.add(base_url)
        logger.warning(
            "llama-server /metrics unavailable; occupancy will read UNKNOWN. "
            "Launch llama-server with --metrics for rich health probing.",
            extra={"backend_url": base_url},
        )


class VllmProbe(_MetricsProbe):
    """Probe strategy for a vLLM backend (``server_type: vllm``)."""

    _names = _VLLM_NAMES

    def _on_metrics_missing(self, base_url: str) -> None:
        """Log a once-per-backend notice that vLLM ``/metrics`` is unavailable."""
        if base_url in self._notified:
            return
        self._notified.add(base_url)
        logger.warning(
            "vLLM /metrics unavailable; occupancy will read UNKNOWN.",
            extra={"backend_url": base_url},
        )


class GenericProbe:
    """Liveness-only strategy for an ``openai-generic`` backend.

    An alive backend reads UNKNOWN (occupancy is not observable); this never
    attempts ``/metrics``.
    """

    async def probe(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        previous: BackendHealth | None,
    ) -> BackendHealth:
        """Return DEAD when liveness fails, otherwise UNKNOWN."""
        checked_at = asyncio.get_running_loop().time()
        start = time.perf_counter()
        health = await _safe_get(client, f"{base_url}/health")
        latency_ms = (time.perf_counter() - start) * 1000.0
        state = (
            BackendState.UNKNOWN if health is not None and health.is_success else BackendState.DEAD
        )
        return BackendHealth(state=state, probe_latency_ms=latency_ms, checked_at=checked_at)


# Registry keyed by server_type. build_probe returns a fresh strategy instance so
# each monitor owns its probes' once-per-backend notice state.
_PROBE_CLASSES: dict[str, type[BackendProbe]] = {
    "llama-server": LlamaServerProbe,
    "vllm": VllmProbe,
    "openai-generic": GenericProbe,
}


def build_probe(server_type: str) -> BackendProbe:
    """Return a fresh probe strategy for a backend's ``server_type``.

    Args:
        server_type: The backend's configured server type.

    Returns:
        A new :class:`BackendProbe` for that server type.

    Raises:
        ValueError: If ``server_type`` is not a known strategy. Config validation
            makes this unreachable in practice.
    """
    try:
        return _PROBE_CLASSES[server_type]()
    except KeyError as exc:
        raise ValueError(f"No probe strategy for server_type {server_type!r}.") from exc
