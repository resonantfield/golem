"""What the API layer records about one run: root span attributes and the run summary.

``summarize_run`` is shared by the root span and by the run summary block a
forced blocking response carries, so the two cannot disagree.
"""

import hashlib
import json
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage

from golem import __version__
from golem.agent.research.models import FindingStatus
from golem.config import GolemConfig, TopologyConfig
from golem.health.monitor import HealthMonitor
from golem.llm.usage import UsageTally
from golem.tracing import AttributeValue, SpanAttributes
from golem.tracing import attributes as attr

logger = logging.getLogger(__name__)

# The flag call_model sets on its budget-stop message (golem.agent.nodes).
_BUDGET_EXHAUSTED_KEY = "budget_exhausted"


@dataclass(frozen=True)
class RunSummary:
    """The outcome of one graph run, read from its final state.

    Args:
        answer: The final answer text.
        direct: Research: whether decompose answered directly. ``None`` for
            Quick.
        rounds: Research: rounds completed. ``None`` for Quick.
        stop_reason: Research: the limit that stopped the run, if one did.
        stopped_on_limit: Research: a hard limit stopped the run. Quick: the
            loop ended on its LLM-call or token budget.
        continuation: Research: a prior report was carried forward into this
            run. ``None`` for Quick.
        findings: Research: finding counts by status. ``None`` for Quick.
        report_outcome: Research: ``"complete"``, ``"truncated"`` or
            ``"modelless"``. ``None`` for Quick and for a research run that
            answered directly.
    """

    answer: str
    direct: bool | None
    rounds: int | None
    stop_reason: str | None
    stopped_on_limit: bool
    continuation: bool | None
    findings: dict[str, int] | None
    report_outcome: str | None = None


def config_sha256(yaml_path: Path) -> str | None:
    """Return the SHA-256 of the config file's bytes, or ``None`` when absent.

    Args:
        yaml_path: The golem.yaml path.

    Returns:
        The hex digest, or ``None`` when the file does not exist.
    """
    try:
        return hashlib.sha256(yaml_path.read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


def summarize_run(state: Mapping[str, Any]) -> RunSummary:
    """Summarize a finished run from its final graph state.

    Args:
        state: The final state: ``ainvoke``'s result, or the checkpoint
            snapshot's values on the streaming path.

    Returns:
        The summary. A research state is recognized by its ``round`` key;
        anything else is summarized as a Quick run.
    """
    messages = state.get("messages") or []
    final = messages[-1] if messages else None
    content = getattr(final, "content", "")
    answer = content if isinstance(content, str) else str(content)

    if "round" not in state:
        budget_stop = isinstance(final, AIMessage) and bool(
            final.additional_kwargs.get(_BUDGET_EXHAUSTED_KEY)
        )
        return RunSummary(
            answer=answer,
            direct=None,
            rounds=None,
            stop_reason=None,
            stopped_on_limit=budget_stop,
            continuation=None,
            findings=None,
        )

    counts = Counter(finding.status.value for finding in state.get("findings") or [])
    return RunSummary(
        answer=answer,
        direct=bool(state.get("direct")),
        rounds=int(state["round"]),
        stop_reason=state.get("stop_reason"),
        stopped_on_limit=bool(state.get("stopped_on_limit")),
        continuation=state.get("carry_forward") is not None,
        findings={status.value: counts.get(status.value, 0) for status in FindingStatus},
        report_outcome=state.get("report_outcome"),
    )


def summary_attributes(summary: RunSummary) -> dict[str, AttributeValue | None]:
    """Build the root span attributes that describe how the run ended.

    Args:
        summary: The run summary.

    Returns:
        Attributes; a value that does not apply to the topology is ``None``
        and is skipped when set.
    """
    out: dict[str, AttributeValue | None] = {
        SpanAttributes.OUTPUT_VALUE: summary.answer,
        "golem.direct": summary.direct,
        "golem.rounds": summary.rounds,
        "golem.stop_reason": summary.stop_reason,
        "golem.stopped_on_limit": summary.stopped_on_limit,
        "golem.continuation": summary.continuation,
        "golem.report.outcome": summary.report_outcome,
    }
    for status, count in (summary.findings or {}).items():
        out[f"golem.findings.{status}"] = count
    return out


def usage_attributes(tally: UsageTally) -> dict[str, AttributeValue | None]:
    """Build the root span's request-usage attributes from the usage tally.

    These are Golem's own keys on purpose: the LLM convention's token count
    attributes belong only on LLM spans, which the trace store sums itself.

    Args:
        tally: The request's usage tally.

    Returns:
        The usage attributes.
    """
    snapshot = tally.snapshot()
    return {
        "golem.usage.prompt_tokens": snapshot.prompt_tokens,
        "golem.usage.completion_tokens": snapshot.completion_tokens,
        "golem.usage.total_tokens": snapshot.total_tokens,
        "golem.usage.llm_calls": tally.llm_calls,
        "golem.usage.calls_without_usage": tally.calls_without_usage,
    }


def _topology_backends(topology: TopologyConfig) -> list[str]:
    """Return the backend names a topology's roles map to, in first-seen order.

    Args:
        topology: The topology config.

    Returns:
        The distinct backend names.
    """
    names: list[str] = []
    for ref in topology.role_backends.values():
        for name in [ref] if isinstance(ref, str) else ref:
            if name not in names:
                names.append(name)
    return names


def _latest_user_text(messages: Sequence[Mapping[str, Any]]) -> str | None:
    """Return the latest user message's content as text, images replaced.

    Args:
        messages: The request's OpenAI-format messages.

    Returns:
        The text, or ``None`` when there is no user message.
    """
    for message in reversed(messages):
        if message.get("role") == "user":
            return attr.content_text(message.get("content"))
    return None


def request_attributes(
    *,
    cfg: GolemConfig,
    topology_key: str,
    request_messages: Sequence[Mapping[str, Any]],
    stream: bool,
    thread_id: str,
    monitor: HealthMonitor | None,
    config_digest: str | None,
) -> dict[str, AttributeValue | None]:
    """Build the root span attributes known once the request is parsed.

    Copies the request's message content, so call it only for a traced
    request.

    Args:
        cfg: The loaded config.
        topology_key: The resolved topology key.
        request_messages: The request's OpenAI-format messages, as received.
        stream: Whether the client asked for a streamed response.
        thread_id: The run's checkpointer thread id.
        monitor: The health monitor, for what each backend reports about
            itself.
        config_digest: SHA-256 of the golem.yaml bytes, or ``None``.

    Returns:
        The attributes.
    """
    topology = cfg.topologies[topology_key]
    backends: dict[str, dict[str, Any]] = {}
    for name in _topology_backends(topology):
        backend_cfg = cfg.backends[name]
        health = monitor.backend_health(name) if monitor is not None else None
        info = health.info if health is not None else None
        backends[name] = {
            "model_name": backend_cfg.model_name,
            "server_type": backend_cfg.server_type,
            "served_model": info.model_name if info is not None else None,
            "server_version": info.version if info is not None else None,
            "context_tokens": info.context_tokens if info is not None else None,
        }
    metadata = {
        "golem_version": __version__,
        "topology": topology_key,
        "role_backends": topology.role_backends,
        "limits": topology.limits.model_dump(mode="json"),
        "config_sha256": config_digest,
        "backends": backends,
    }
    return {
        SpanAttributes.AGENT_NAME: topology.display_name,
        SpanAttributes.INPUT_VALUE: _latest_user_text(request_messages),
        SpanAttributes.METADATA: json.dumps(metadata, ensure_ascii=False, default=str),
        "golem.topology": topology_key,
        "golem.builder": topology.builder,
        "golem.stream": stream,
        "golem.thread_id": thread_id,
        "golem.request.messages": attr.messages_json(request_messages),
    }
