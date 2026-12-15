"""Tests for the ``tool.<name>`` span opened around every tool call in execute_tools."""

import asyncio
import json
from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from openinference.semconv.trace import (
    OpenInferenceMimeTypeValues,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)
from opentelemetry.trace import StatusCode
from pydantic import BaseModel

from golem import tracing
from golem.agent.nodes import execute_tools
from golem.agent.research.models import Source, SourceOrigin
from golem.agent.state import AgentState
from golem.config import TopologyLimits
from golem.exceptions import ToolNotFoundError
from golem.status import CollectingStatusEmitter, StatusEmitter
from golem.tools.base import BaseTool, ToolMetadata, ToolResult
from golem.tools.fetch_webpage import PROVENANCE_REJECTION
from golem.tools.registry import ToolRegistry
from tests.tracing.support import MemoryTracing, attrs, parent_name

UNKNOWN_NOPE = (
    "there is no tool named 'nope'. Available tools: probe. "
    "Call one of those, or answer without a tool call."
)


class _ProbeArgs(BaseModel):
    mode: str = "ok"
    text: str = ""
    delay: float = 0.0


class _ProbeTool(BaseTool[_ProbeArgs]):
    """A tool whose outcome the arguments choose."""

    @property
    def metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name="probe", description="Test tool.", args_schema=_ProbeArgs, tags=frozenset()
        )

    async def execute(self, args: _ProbeArgs, emitter: StatusEmitter) -> ToolResult:
        if args.delay:
            await asyncio.sleep(args.delay)
        if args.mode == "soft_failure":
            return ToolResult(success=False, data="", error="service said no")
        if args.mode == "long_failure":
            return ToolResult(success=False, data="", error="e" * 500)
        if args.mode == "raises":
            raise RuntimeError("tool blew up")
        if args.mode == "rejected":
            return ToolResult(success=False, data="", error=PROVENANCE_REJECTION)
        if args.mode == "sourced":
            return ToolResult(
                success=True,
                data=f"page:{args.text}",
                sources=[
                    Source(url="https://example.com/a", title="A", origin=SourceOrigin.SEARCHED)
                ],
            )
        return ToolResult(success=True, data=f"echo:{args.text}")


@pytest.fixture
def mem() -> Iterator[MemoryTracing]:
    """An in-memory tracing runtime."""
    memory = MemoryTracing()
    yield memory
    memory.close()


@pytest.fixture
def registry() -> ToolRegistry:
    """A registry holding the probe tool."""
    reg = ToolRegistry()
    reg.register(_ProbeTool())
    return reg


def _state(calls: list[dict[str, Any]], *, tool_calls_used: int = 0) -> AgentState:
    tool_calls = [
        {"name": c.get("name", "probe"), "args": c["args"], "id": c["id"], "type": "tool_call"}
        for c in calls
    ]
    return AgentState(
        messages=[HumanMessage(content="q"), AIMessage(content="", tool_calls=tool_calls)],
        status_updates=[],
        correlation_id="cid",
        budget_usage={"llm_calls": 1, "tool_calls": tool_calls_used, "total_tokens": 0},
    )


async def _run(registry: ToolRegistry, state: AgentState, **limits: Any) -> dict[str, Any]:  # noqa: ANN401
    return await execute_tools(
        state,
        registry=registry,
        emitter=CollectingStatusEmitter(),
        limits=TopologyLimits(**limits),
    )


async def test_untraced_call_opens_no_span(mem: MemoryTracing, registry: ToolRegistry) -> None:
    await _run(registry, _state([{"id": "c1", "args": {"text": "x"}}]))
    assert mem.spans() == []


async def test_success(mem: MemoryTracing, registry: ToolRegistry) -> None:
    with mem.request():
        await _run(registry, _state([{"id": "c1", "args": {"text": "hello"}}]))
    spans = mem.spans()
    span = mem.one("tool.probe")
    got = attrs(span)
    assert parent_name(span, spans) == "golem.request"
    assert got[SpanAttributes.OPENINFERENCE_SPAN_KIND] == OpenInferenceSpanKindValues.TOOL.value
    assert got[SpanAttributes.TOOL_NAME] == "probe"
    assert got[SpanAttributes.TOOL_ID] == "c1"
    assert json.loads(got[SpanAttributes.INPUT_VALUE]) == {"text": "hello"}
    assert got[SpanAttributes.INPUT_MIME_TYPE] == OpenInferenceMimeTypeValues.JSON.value
    assert got[SpanAttributes.OUTPUT_VALUE] == "echo:hello"
    assert got["golem.tool.success"] is True
    assert got["golem.tool.billed"] is True
    assert "golem.tool.error" not in got
    assert "golem.tool.sources" not in got
    assert "golem.tool.refused" not in got
    assert span.status.status_code is StatusCode.OK


async def test_sources_are_recorded(mem: MemoryTracing, registry: ToolRegistry) -> None:
    with mem.request():
        await _run(registry, _state([{"id": "c1", "args": {"mode": "sourced", "text": "p"}}]))
    got = attrs(mem.one("tool.probe"))
    assert json.loads(got["golem.tool.sources"]) == [
        {"url": "https://example.com/a", "title": "A", "origin": "searched"}
    ]


async def test_soft_failure(mem: MemoryTracing, registry: ToolRegistry) -> None:
    with mem.request():
        await _run(registry, _state([{"id": "c1", "args": {"mode": "soft_failure"}}]))
    span = mem.one("tool.probe")
    got = attrs(span)
    assert got["golem.tool.success"] is False
    assert got["golem.tool.error"] == "service said no"
    # The content string the model receives.
    assert got[SpanAttributes.OUTPUT_VALUE] == "Error: service said no"
    assert got["golem.tool.billed"] is True
    # A tool that reports failure ends its span ERROR, described by the tool's
    # own error text. Nothing was raised, so there is no exception event.
    assert span.status.status_code is StatusCode.ERROR
    assert span.status.description == "service said no"
    assert [e.name for e in span.events] == []
    # The failure stays on the tool span: the request went on.
    assert mem.one("golem.request").status.status_code is StatusCode.OK


async def test_failed_tool_under_a_node_span_leaves_the_parents_ok(
    mem: MemoryTracing, registry: ToolRegistry
) -> None:
    with mem.request(), tracing.span("quick.tools", kind=tracing.CHAIN):
        await _run(registry, _state([{"id": "c1", "args": {"mode": "soft_failure"}}]))
    assert mem.one("tool.probe").status.status_code is StatusCode.ERROR
    assert mem.one("quick.tools").status.status_code is StatusCode.OK
    assert mem.one("golem.request").status.status_code is StatusCode.OK


async def test_failure_description_is_cut_to_200_characters(
    mem: MemoryTracing, registry: ToolRegistry
) -> None:
    with mem.request():
        await _run(registry, _state([{"id": "c1", "args": {"mode": "long_failure"}}]))
    span = mem.one("tool.probe")
    assert span.status.description == "e" * 200
    # The attribute keeps the whole text.
    assert attrs(span)["golem.tool.error"] == "e" * 500


async def test_tool_that_raises_is_a_failed_result_and_an_error_span(
    mem: MemoryTracing, registry: ToolRegistry
) -> None:
    # BaseTool.run turns the exception into a failed result, so the span sees a
    # result, not an exception.
    with mem.request():
        await _run(registry, _state([{"id": "c1", "args": {"mode": "raises"}}]))
    span = mem.one("tool.probe")
    assert span.status.status_code is StatusCode.ERROR
    assert "tool blew up" in (span.status.description or "")
    assert [e.name for e in span.events] == []


async def test_provenance_rejection_is_not_billed(
    mem: MemoryTracing, registry: ToolRegistry
) -> None:
    with mem.request():
        update = await _run(registry, _state([{"id": "c1", "args": {"mode": "rejected"}}]))
    got = attrs(mem.one("tool.probe"))
    assert got["golem.tool.success"] is False
    assert got["golem.tool.error"] == PROVENANCE_REJECTION
    assert got["golem.tool.billed"] is False
    assert update["budget_usage"]["tool_calls"] == 0
    assert mem.one("tool.probe").status.status_code is StatusCode.ERROR


async def test_budget_exhausted_refusals(mem: MemoryTracing, registry: ToolRegistry) -> None:
    state = _state(
        [{"id": "c1", "args": {"text": "a"}}, {"id": "c2", "args": {"text": "b"}}],
        tool_calls_used=3,
    )
    with mem.request():
        update = await _run(registry, state, max_tool_calls=3)
    refused = mem.by_name("tool.probe")
    assert sorted(attrs(s)[SpanAttributes.TOOL_ID] for s in refused) == ["c1", "c2"]
    for span in refused:
        got = attrs(span)
        assert got["golem.tool.refused"] == "tool_budget_exhausted"
        assert got[SpanAttributes.OUTPUT_VALUE] == "Tool call budget exhausted."
        assert json.loads(got[SpanAttributes.INPUT_VALUE]) in ({"text": "a"}, {"text": "b"})
        assert span.status.status_code is not StatusCode.ERROR
    assert [m.content for m in update["messages"]] == ["Tool call budget exhausted."] * 2


async def test_unknown_tool_is_a_failed_result_on_a_tool_unknown_span(
    mem: MemoryTracing, registry: ToolRegistry
) -> None:
    state = _state([{"id": "c1", "name": "nope", "args": {"x": 1}}], tool_calls_used=2)
    with mem.request():
        update = await _run(registry, state)
    assert mem.by_name("tool.nope") == []
    span = mem.one("tool.unknown")
    got = attrs(span)
    # The requested name is an attribute, not part of the span name.
    assert got[SpanAttributes.TOOL_NAME] == "nope"
    assert got[SpanAttributes.TOOL_ID] == "c1"
    assert json.loads(got[SpanAttributes.INPUT_VALUE]) == {"x": 1}
    assert got["golem.tool.success"] is False
    assert got["golem.tool.error"] == UNKNOWN_NOPE
    assert got[SpanAttributes.OUTPUT_VALUE] == f"Error: {UNKNOWN_NOPE}"
    assert got["golem.tool.billed"] is False
    # Contained: no exception left the span. It fails like any failed tool.
    assert [e.name for e in span.events] == []
    assert span.status.status_code is StatusCode.ERROR
    assert span.status.description == UNKNOWN_NOPE
    assert parent_name(span, mem.spans()) == "golem.request"
    assert [m.content for m in update["messages"]] == [f"Error: {UNKNOWN_NOPE}"]
    assert update["budget_usage"]["tool_calls"] == 2


async def test_registry_invoke_still_raises_for_an_unknown_name(registry: ToolRegistry) -> None:
    with pytest.raises(ToolNotFoundError):
        await registry.invoke("nope", {}, CollectingStatusEmitter())


async def test_concurrent_calls_of_one_tool_are_paired(
    mem: MemoryTracing, registry: ToolRegistry
) -> None:
    # The first call finishes last, so a pairing by completion order would swap them.
    state = _state(
        [
            {"id": "slow", "args": {"text": "first", "delay": 0.05}},
            {"id": "fast", "args": {"text": "second"}},
        ]
    )
    with mem.request():
        await _run(registry, state)
    by_id = {attrs(s)[SpanAttributes.TOOL_ID]: s for s in mem.by_name("tool.probe")}
    assert set(by_id) == {"slow", "fast"}
    assert attrs(by_id["slow"])[SpanAttributes.OUTPUT_VALUE] == "echo:first"
    assert json.loads(attrs(by_id["slow"])[SpanAttributes.INPUT_VALUE])["text"] == "first"
    assert attrs(by_id["fast"])[SpanAttributes.OUTPUT_VALUE] == "echo:second"
    # They overlapped: the fast call ended before the slow one.
    assert by_id["fast"].end_time < by_id["slow"].end_time  # type: ignore[operator]
    assert by_id["slow"].start_time < by_id["fast"].end_time  # type: ignore[operator]
