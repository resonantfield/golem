"""Server-type-aware backend health probes.

The monitor probes each backend through a strategy chosen by its
``server_type``. Every strategy first checks liveness (``GET {base}/health``);
a dead backend short-circuits to :attr:`BackendState.DEAD`. The metrics-backed
strategies (llama-server, vLLM) then read the server's native Prometheus
``/metrics`` to distinguish IDLE, BUSY, and UNKNOWN occupancy and, across two
samples, whether a BUSY backend is making token progress. The generic strategy
is liveness only.

Each metrics-backed strategy then enriches the sample for the status page: what
the server reports about itself (:class:`BackendInfo`, for config-versus-reported
checks), a decode throughput over the probe window, and server-specific readings
(llama-server slots and MTP acceptance; vLLM queue time, preemptions, and KV
capacity). Enrichment reads are best effort: a missing or malformed endpoint
leaves its fields ``None`` and never changes the occupancy classification.

All metric names and response shapes are pinned from live captures of the actual
fleet, with the capture date beside each constant, because they drift across
server versions. The admission layer consumes only ``BackendHealth.state`` and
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
from typing import Final, Protocol, TypeVar, runtime_checkable

import httpx
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

logger = logging.getLogger(__name__)

# Leading token of a Prometheus sample line, up to a label block or whitespace.
_METRIC_NAME_RE = re.compile(r"[^\s{]+")
# One name="value" pair inside a label block; values may contain escaped chars.
_LABEL_RE = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')
# A backslash escape inside a label value (Prometheus escapes \\, \", and \n).
_LABEL_ESCAPE_RE = re.compile(r"\\(.)")

_T = TypeVar("_T")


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


class BackendInfo(BaseModel):
    """What a backend reports about itself, for config-versus-reported checks.

    Every field is ``None`` when the server does not report it or the read failed.

    Args:
        version: Server version or build string (vLLM ``/version``; llama-server
            ``/props`` ``build_info``).
        model_name: The served model id (vLLM) or alias (llama-server).
        context_tokens: Context length per request (llama-server ``n_ctx``; vLLM
            ``max_model_len``).
        slots: Concurrent request slots (llama-server ``total_slots``). vLLM
            reports no slot count.
        vision: Whether the server accepts image input (llama-server
            ``modalities.vision``).
        kv_capacity_tokens: Total KV-cache capacity in tokens (vLLM).
        kv_max_concurrency: How many full-context requests the KV cache can hold
            at once (vLLM); the ceiling for a configured slot count.
    """

    model_config = ConfigDict(frozen=True)

    version: str | None = None
    model_name: str | None = None
    context_tokens: int | None = None
    slots: int | None = None
    vision: bool | None = None
    kv_capacity_tokens: int | None = None
    kv_max_concurrency: float | None = None


class SlotSample(BaseModel):
    """One llama-server slot as read from ``/slots``.

    Args:
        id: The slot index.
        task_id: The id of the request the slot holds or last held; a change
            between samples means a different request.
        is_processing: Whether the slot is running a request now.
        n_decoded: Tokens decoded so far for the slot's current request.
    """

    model_config = ConfigDict(frozen=True)

    id: int
    task_id: int | None = None
    is_processing: bool
    n_decoded: int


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
        throughput_tokens_per_s: Decode tokens per second over the window since
            the previous sample, or ``None`` when idle or not determinable (no
            previous sample, a counter reset, or on llama-server a window that
            spans two requests).
        kv_cache_usage: KV-cache utilization in ``0..1`` (vLLM only), or ``None``.
        probe_latency_ms: Round-trip of the liveness probe in milliseconds.
        checked_at: Loop-clock timestamp (``loop.time()``) the probe started at.
        info: What the server reports about itself, or ``None`` if nothing was
            readable.
        slots: Per-slot state from llama-server ``/slots``, or ``None``.
        peak_sequence_tokens: Largest prompt-plus-generation length the
            llama-server has seen since it started, or ``None``.
        spec_acceptance_rate: Lifetime fraction of MTP draft tokens accepted
            (llama-server), or ``None`` without speculative decoding.
        spec_tokens_per_step: Lifetime tokens emitted per verification step
            (llama-server), or ``None`` without speculative decoding.
        preemptions_total: Cumulative request preemptions (vLLM), or ``None``.
        queue_time_sum_s: Raw cumulative queue-time sum (vLLM), kept for the
            next sample's window.
        queue_time_count: Raw cumulative queue-time count (vLLM), kept for the
            next sample's window.
        mean_queue_time_s: Mean queue time of requests that left the queue in the
            window since the previous sample (vLLM), or ``None`` when none did.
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
    info: BackendInfo | None = None
    slots: tuple[SlotSample, ...] | None = None
    peak_sequence_tokens: int | None = None
    spec_acceptance_rate: float | None = None
    spec_tokens_per_step: float | None = None
    preemptions_total: int | None = None
    queue_time_sum_s: float | None = None
    queue_time_count: int | None = None
    mean_queue_time_s: float | None = None


class BackendStatusRow(BaseModel):
    """A backend's health enriched with monitor-derived flags for the status page.

    Args:
        health: The latest probe snapshot.
        stalled: Whether the backend has been busy without progress for the
            monitor's stall threshold.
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


def parse_metric_labels(text: str, name: str) -> dict[str, str] | None:
    """Return the label set of the first sample line for ``name``.

    For info-style metrics (such as vLLM's ``cache_config_info``) whose payload
    is in the labels rather than the value. Matches the metric name exactly, as
    :func:`parse_metrics` does, and unescapes label values. Never raises.

    Args:
        text: The raw ``/metrics`` response body.
        name: The metric name to find.

    Returns:
        A label-name-to-value mapping (empty when the sample has no labels), or
        ``None`` when no sample line for ``name`` exists.
    """
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _METRIC_NAME_RE.match(line)
        if match is None or match.group(0) != name:
            continue
        rest = line[match.end() :]
        if not rest.startswith("{"):
            return {}
        return {
            key: _LABEL_ESCAPE_RE.sub(lambda m: "\n" if m.group(1) == "n" else m.group(1), value)
            for key, value in _LABEL_RE.findall(rest)
        }
    return None


def _label_int(labels: dict[str, str] | None, key: str) -> int | None:
    """Read an integer label value, or ``None`` when absent or not an integer."""
    if labels is None or key not in labels:
        return None
    try:
        return int(labels[key])
    except ValueError:  # vLLM renders unset values as the string "None"
        return None


def _label_float(labels: dict[str, str] | None, key: str) -> float | None:
    """Read a float label value, or ``None`` when absent or not a number."""
    if labels is None or key not in labels:
        return None
    try:
        return float(labels[key])
    except ValueError:  # vLLM renders unset values as the string "None"
        return None


def _info_or_none(info: BackendInfo) -> BackendInfo | None:
    """Collapse an info with no readable field to ``None``."""
    return info if any(v is not None for v in info.model_dump().values()) else None


@dataclass(frozen=True)
class _MetricNames:
    """The pinned metric names one metrics-backed strategy reads."""

    running: str
    waiting: str
    progress_counter: str
    generation_tokens: str | None = None
    kv_cache: str | None = None

    def all(self) -> list[str]:
        """Return every configured metric name (dropping unset optionals)."""
        names = [self.running, self.waiting, self.progress_counter]
        names += [n for n in (self.generation_tokens, self.kv_cache) if n is not None]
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
        # Endpoint URLs already warned about an unexpected response shape.
        self._notified_shapes: set[str] = set()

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
            unknown = BackendHealth(
                state=BackendState.UNKNOWN, probe_latency_ms=latency_ms, checked_at=checked_at
            )
            return await self._enrich(client, base_url, unknown, None, previous)

        parsed = parse_metrics(metrics.text, self._names.all())
        running = _as_int(parsed[self._names.running])
        waiting = _as_int(parsed[self._names.waiting])
        progress = parsed[self._names.progress_counter]
        generation = (
            parsed[self._names.generation_tokens] if self._names.generation_tokens else None
        )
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

        classified = BackendHealth(
            state=state,
            progressing=progressing,
            requests_running=running,
            requests_waiting=waiting,
            progress_counter=progress,
            generation_tokens_total=generation,
            kv_cache_usage=kv_cache,
            probe_latency_ms=latency_ms,
            checked_at=checked_at,
        )
        return await self._enrich(client, base_url, classified, metrics.text, previous)

    async def _enrich(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        health: BackendHealth,
        metrics_text: str | None,
        previous: BackendHealth | None,
    ) -> BackendHealth:
        """Hook: add strategy-specific readings to a classified sample.

        Runs after occupancy is classified, so it can never change ``state`` or
        ``progressing``. The default adds nothing.

        Args:
            client: The probe round's HTTP client.
            base_url: The backend base URL without a ``/v1`` suffix.
            health: The classified sample.
            metrics_text: The ``/metrics`` body, or ``None`` when it was missing.
            previous: The prior sample, for window deltas.

        Returns:
            The sample with any extra readings filled in.
        """
        return health

    def _read_json(
        self,
        base_url: str,
        path: str,
        response: httpx.Response | None,
        adapter: TypeAdapter[_T],
    ) -> _T | None:
        """Validate an enrichment endpoint's JSON body, or ``None`` if unusable.

        A transport error or non-2xx status is an expected absence (an endpoint
        disabled by a server flag) and is silent. A body that does not validate
        means the pinned shape drifted, so it warns once per backend and path.

        Args:
            base_url: The backend base URL, for the once-per-backend notice.
            path: The endpoint path, for the notice.
            response: The response, or ``None`` after a transport error.
            adapter: The pinned response shape.

        Returns:
            The validated body, or ``None``.
        """
        if response is None or not response.is_success:
            return None
        try:
            return adapter.validate_json(response.text)
        except ValidationError as exc:
            key = f"{base_url}{path}"
            if key not in self._notified_shapes:
                self._notified_shapes.add(key)
                logger.warning(
                    "backend endpoint returned an unexpected shape; its readings stay empty",
                    extra={
                        "backend_url": base_url,
                        "path": path,
                        "errors": exc.error_count(),
                        "first_error": exc.errors()[0]["msg"] if exc.errors() else None,
                    },
                )
            return None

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
# Re-confirmed on build dde879b (2026-11-04): n_decode_total still advances live
# under MTP speculative decoding despite its help text, at ~2.5 tokens per call.
# The predicted_tokens_seconds gauge is deliberately not read: it is a lifetime
# average updated at request completion, so it reads 0.0 on a fresh server and
# never reflects current speed. Throughput comes from /slots instead.
_LLAMA_NAMES = _MetricNames(
    running="llamacpp:requests_processing",
    waiting="llamacpp:requests_deferred",
    progress_counter="llamacpp:n_decode_total",
    generation_tokens="llamacpp:tokens_predicted_total",
)

# llama-server enrichment metrics, pinned from a live capture on 2026-11-04
# (build dde879b). The spec_decode counters are tallied only when a request
# completes (two mid-generation reads held steady while n_decode_total advanced),
# so they back a lifetime MTP acceptance figure, not a live one.
_LLAMA_PEAK_TOKENS: Final = "llamacpp:n_tokens_max"
_LLAMA_SPEC_DRAFT_TOKENS: Final = "llamacpp:spec_decode_num_draft_tokens_total"
_LLAMA_SPEC_ACCEPTED: Final = "llamacpp:spec_decode_num_accepted_tokens_total"
_LLAMA_SPEC_STEPS: Final = "llamacpp:spec_decode_num_drafts_total"
_LLAMA_EXTRA_NAMES: Final = (
    _LLAMA_PEAK_TOKENS,
    _LLAMA_SPEC_DRAFT_TOKENS,
    _LLAMA_SPEC_ACCEPTED,
    _LLAMA_SPEC_STEPS,
)

# vLLM 0.22.1 /metrics names, pinned from a live capture 2026-07-24 and still
# served by 0.32.0 (2026-11-04). Names drift across versions (0.22.1 uses
# kv_cache_usage_perc, not the older gpu_cache_usage_perc); keep them here with
# the capture date. vLLM updates generation_tokens_total continuously, so it
# doubles as the progress counter, the informational token total, and the
# source of windowed throughput (vLLM exports no throughput gauge).
_VLLM_NAMES = _MetricNames(
    running="vllm:num_requests_running",
    waiting="vllm:num_requests_waiting",
    progress_counter="vllm:generation_tokens_total",
    generation_tokens="vllm:generation_tokens_total",
    kv_cache="vllm:kv_cache_usage_perc",
)

# vLLM enrichment metrics, pinned from a live capture on 2026-11-04 (0.32.0). The
# cache capacity lives in cache_config_info's labels, not its value.
_VLLM_PREEMPTIONS: Final = "vllm:num_preemptions_total"
_VLLM_QUEUE_SUM: Final = "vllm:request_queue_time_seconds_sum"
_VLLM_QUEUE_COUNT: Final = "vllm:request_queue_time_seconds_count"
_VLLM_CACHE_CONFIG: Final = "vllm:cache_config_info"
_VLLM_EXTRA_NAMES: Final = (_VLLM_PREEMPTIONS, _VLLM_QUEUE_SUM, _VLLM_QUEUE_COUNT)


# -- Pinned enrichment response shapes ------------------------------------------
# Only the fields Golem reads; everything else is ignored, so unrelated additions
# in later server versions do not break validation.


class _LlamaGenerationSettings(BaseModel):
    """``/props`` ``default_generation_settings``: only the context size."""

    n_ctx: int | None = None


class _LlamaModalities(BaseModel):
    """``/props`` ``modalities``: only image input."""

    vision: bool | None = None


class _LlamaProps(BaseModel):
    """llama-server ``GET /props`` (shape pinned from build dde879b, 2026-11-04)."""

    build_info: str | None = None
    model_alias: str | None = None
    total_slots: int | None = None
    default_generation_settings: _LlamaGenerationSettings | None = None
    modalities: _LlamaModalities | None = None


class _LlamaNextToken(BaseModel):
    """One ``next_token`` entry of a ``/slots`` slot."""

    n_decoded: int = 0


class _LlamaSlot(BaseModel):
    """One slot of llama-server ``GET /slots`` (build dde879b, 2026-11-04).

    ``next_token`` is a one-element list on dde879b although the server README
    documents an object; both are accepted.
    """

    id: int
    id_task: int | None = None
    is_processing: bool = False
    next_token: list[_LlamaNextToken] | _LlamaNextToken | None = None

    def n_decoded(self) -> int:
        """Return the slot's decoded-token count, or 0 when absent."""
        if isinstance(self.next_token, list):
            return self.next_token[0].n_decoded if self.next_token else 0
        return self.next_token.n_decoded if self.next_token is not None else 0


class _VllmVersion(BaseModel):
    """vLLM ``GET /version``."""

    version: str | None = None


class _VllmModelCard(BaseModel):
    """One entry of vLLM ``GET /v1/models``; ``max_model_len`` is a vLLM extension."""

    id: str | None = None
    max_model_len: int | None = None


class _VllmModels(BaseModel):
    """vLLM ``GET /v1/models``."""

    data: list[_VllmModelCard] = Field(default_factory=list)


_LLAMA_PROPS = TypeAdapter(_LlamaProps)
_LLAMA_SLOTS = TypeAdapter(list[_LlamaSlot])
_VLLM_VERSION = TypeAdapter(_VllmVersion)
_VLLM_MODELS = TypeAdapter(_VllmModels)


def _elapsed(health: BackendHealth, previous: BackendHealth | None) -> float | None:
    """Seconds between two samples on the loop clock, or ``None`` if not positive."""
    if previous is None:
        return None
    elapsed = health.checked_at - previous.checked_at
    return elapsed if elapsed > 0 else None


def _counter_rate(
    current: float | None, prior: float | None, elapsed: float | None
) -> float | None:
    """Per-second rate of a monotonic counter, or ``None`` if unknown or reset."""
    if current is None or prior is None or elapsed is None or current < prior:
        return None
    return (current - prior) / elapsed


def _window_mean(
    current: tuple[float | None, int | None], prior: tuple[float | None, int | None]
) -> float | None:
    """Mean of a histogram's observations between two (sum, count) samples.

    Args:
        current: This sample's cumulative ``(sum, count)``.
        prior: The previous sample's cumulative ``(sum, count)``.

    Returns:
        The mean observation in the window, or ``None`` when either sample is
        missing, nothing was observed in the window, or a counter reset.
    """
    total, count = current
    prior_total, prior_count = prior
    if total is None or count is None or prior_total is None or prior_count is None:
        return None
    if count <= prior_count or total < prior_total:
        return None
    return (total - prior_total) / (count - prior_count)


def _slot_throughput(
    slots: tuple[SlotSample, ...] | None,
    previous: BackendHealth | None,
    elapsed: float | None,
) -> float | None:
    """Decode tokens per second from slots that ran the same request in both samples.

    A slot counts only if it is processing now, was processing at the previous
    sample, and still holds the same task: a changed task means the window spans
    two requests and has no honest rate. With several slots, only the matched
    ones contribute.

    Args:
        slots: This sample's slots.
        previous: The prior sample.
        elapsed: Seconds between the samples.

    Returns:
        Tokens per second, or ``None`` when no slot ran the same request across
        the window.
    """
    if slots is None or previous is None or previous.slots is None or elapsed is None:
        return None
    before = {slot.id: slot for slot in previous.slots if slot.is_processing}
    decoded = 0
    matched = False
    for slot in slots:
        prior = before.get(slot.id)
        same_request = (
            prior is not None and slot.task_id is not None and prior.task_id == slot.task_id
        )
        if slot.is_processing and prior is not None and same_request:
            # A lower count on the same task should not happen; clamp to zero
            # rather than report a negative rate.
            decoded += max(0, slot.n_decoded - prior.n_decoded)
            matched = True
    return decoded / elapsed if matched else None


class LlamaServerProbe(_MetricsProbe):
    """Probe strategy for a llama-server backend (``server_type: llama-server``)."""

    _names = _LLAMA_NAMES

    async def _enrich(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        health: BackendHealth,
        metrics_text: str | None,
        previous: BackendHealth | None,
    ) -> BackendHealth:
        """Add server info from ``/props``, slot throughput, and MTP acceptance."""
        props_response, slots_response = await asyncio.gather(
            _safe_get(client, f"{base_url}/props"),
            _safe_get(client, f"{base_url}/slots"),
        )
        props = self._read_json(base_url, "/props", props_response, _LLAMA_PROPS)
        raw_slots = self._read_json(base_url, "/slots", slots_response, _LLAMA_SLOTS)

        info = None
        if props is not None:
            settings = props.default_generation_settings
            info = _info_or_none(
                BackendInfo(
                    version=props.build_info,
                    model_name=props.model_alias,
                    context_tokens=settings.n_ctx if settings is not None else None,
                    slots=props.total_slots,
                    vision=props.modalities.vision if props.modalities is not None else None,
                )
            )
        slots = None
        if raw_slots is not None:
            slots = tuple(
                SlotSample(
                    id=slot.id,
                    task_id=slot.id_task,
                    is_processing=slot.is_processing,
                    n_decoded=slot.n_decoded(),
                )
                for slot in raw_slots
            )

        extra = parse_metrics(metrics_text, _LLAMA_EXTRA_NAMES) if metrics_text else {}
        draft_tokens = extra.get(_LLAMA_SPEC_DRAFT_TOKENS)
        accepted = extra.get(_LLAMA_SPEC_ACCEPTED)
        steps = extra.get(_LLAMA_SPEC_STEPS)
        acceptance = None
        per_step = None
        if draft_tokens and accepted is not None:
            acceptance = accepted / draft_tokens
        if steps and accepted is not None:
            # Each verification step emits one target token plus its accepted drafts.
            per_step = (steps + accepted) / steps

        update: dict[str, object] = {
            "info": info,
            "slots": slots,
            "throughput_tokens_per_s": _slot_throughput(
                slots, previous, _elapsed(health, previous)
            ),
            "peak_sequence_tokens": _as_int(extra.get(_LLAMA_PEAK_TOKENS)),
            "spec_acceptance_rate": acceptance,
            "spec_tokens_per_step": per_step,
        }
        return health.model_copy(update=update)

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

    async def _enrich(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        health: BackendHealth,
        metrics_text: str | None,
        previous: BackendHealth | None,
    ) -> BackendHealth:
        """Add server info, windowed throughput and queue time, and preemptions."""
        version_response, models_response = await asyncio.gather(
            _safe_get(client, f"{base_url}/version"),
            _safe_get(client, f"{base_url}/v1/models"),
        )
        version = self._read_json(base_url, "/version", version_response, _VLLM_VERSION)
        models = self._read_json(base_url, "/v1/models", models_response, _VLLM_MODELS)
        card = models.data[0] if models is not None and models.data else None
        labels = parse_metric_labels(metrics_text, _VLLM_CACHE_CONFIG) if metrics_text else None
        info = _info_or_none(
            BackendInfo(
                version=version.version if version is not None else None,
                model_name=card.id if card is not None else None,
                context_tokens=card.max_model_len if card is not None else None,
                kv_capacity_tokens=_label_int(labels, "kv_cache_size_tokens"),
                kv_max_concurrency=_label_float(labels, "kv_cache_max_concurrency"),
            )
        )

        extra = parse_metrics(metrics_text, _VLLM_EXTRA_NAMES) if metrics_text else {}
        queue_sum = extra.get(_VLLM_QUEUE_SUM)
        queue_count = _as_int(extra.get(_VLLM_QUEUE_COUNT))
        elapsed = _elapsed(health, previous)

        throughput = None
        if health.state is BackendState.BUSY and previous is not None:
            throughput = _counter_rate(
                health.generation_tokens_total, previous.generation_tokens_total, elapsed
            )
        mean_queue = None
        if previous is not None:
            mean_queue = _window_mean(
                (queue_sum, queue_count), (previous.queue_time_sum_s, previous.queue_time_count)
            )

        update: dict[str, object] = {
            "info": info,
            "throughput_tokens_per_s": throughput,
            "preemptions_total": _as_int(extra.get(_VLLM_PREEMPTIONS)),
            "queue_time_sum_s": queue_sum,
            "queue_time_count": queue_count,
            "mean_queue_time_s": mean_queue,
        }
        return health.model_copy(update=update)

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
