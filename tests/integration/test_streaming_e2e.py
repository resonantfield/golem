"""Integration test for the real-time SSE streaming path (_stream_graph).

Drives a real compiled ReAct graph through the SSE generator with a scripted
mock LLM client. Verifies that status events stream before the final answer
(real-time ordering, not all-at-once-at-end) and that the custom-stream chunk
shape yields StatusEvent objects in LangGraph 1.2.2.
"""

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from golem.agent.graph import build_react_graph
from golem.api.app import _stream_graph
from golem.config import GolemConfig
from golem.llm.router import ModelRouter
from golem.tools.calculator import CalculatorTool
from golem.tools.registry import ToolRegistry
from tests.conftest import make_scripted_client


def _build_streaming_graph(responses: list[AIMessage], config: GolemConfig) -> Any:  # noqa: ANN401
    """Build a compiled ReAct graph wired to a scripted mock client."""
    client = make_scripted_client(responses)
    router = ModelRouter(clients={"mock": client}, configs=config.backends)
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    topology = config.topologies["mock"]
    return build_react_graph(registry, router, topology, config)


async def test_stream_graph_streams_status_then_final_answer(test_config: GolemConfig) -> None:
    """Status events stream in real time, before the final answer and [DONE]."""
    tool_call = {"name": "calculator", "args": {"expression": "2+2"}, "id": "tc-1"}
    responses = [
        AIMessage(content="", tool_calls=[tool_call]),
        AIMessage(content="The answer is 4."),
    ]
    graph = _build_streaming_graph(responses, test_config)

    initial_state: dict[str, Any] = {
        "messages": [HumanMessage(content="what is 2+2")],
        "status_updates": [],
        "correlation_id": "test-corr",
        "budget_usage": {"llm_calls": 0, "tool_calls": 0, "total_tokens": 0},
    }

    chunks = [
        chunk async for chunk in _stream_graph(graph, initial_state, "test-thread", "test-corr")
    ]
    body = "".join(chunks)

    # Status events reached the client (tool call status mentions the tool name).
    assert "calculator" in body
    # The final answer reached the client.
    assert "The answer is 4." in body
    # Terminal sentinel present.
    assert body.rstrip().endswith("[DONE]")

    # Real-time ordering: a status chunk arrives before the final-answer chunk.
    status_idx = next(i for i, c in enumerate(chunks) if "calculator" in c)
    answer_idx = next(i for i, c in enumerate(chunks) if "The answer is 4." in c)
    assert status_idx < answer_idx

    # Status and answer travel in different delta fields, so nothing divides them.
    assert '"reasoning_content"' in chunks[status_idx]
    assert '"content"' in chunks[answer_idx]
    assert "---" not in body


async def test_stream_graph_ends_with_done_sentinel(test_config: GolemConfig) -> None:
    """Even with no tool calls, the stream ends with the [DONE] sentinel."""
    responses = [AIMessage(content="Direct answer, no tools.")]
    graph = _build_streaming_graph(responses, test_config)

    initial_state: dict[str, Any] = {
        "messages": [HumanMessage(content="hello")],
        "status_updates": [],
        "correlation_id": "test-corr",
        "budget_usage": {"llm_calls": 0, "tool_calls": 0, "total_tokens": 0},
    }

    chunks = [
        chunk async for chunk in _stream_graph(graph, initial_state, "test-thread-2", "test-corr")
    ]
    body = "".join(chunks)

    assert "Direct answer, no tools." in body
    assert body.rstrip().endswith("[DONE]")


async def test_stream_with_think_tag_in_reasoning_keeps_report_outside_block(
    test_config: GolemConfig,
) -> None:
    """A loop turn whose reasoning is the bare ``<think>`` (the run 12 shape: a
    tool-call turn with no thinking text) must not put a raw tag on the wire.
    Open WebUI would open a reasoning block at it and hold every later chunk,
    the final answer included, inside a collapsed dropdown."""
    tool_call = {"name": "calculator", "args": {"expression": "2+2"}, "id": "tc-1"}
    responses = [
        AIMessage(
            content="",
            tool_calls=[tool_call],
            additional_kwargs={"reasoning_content": "<think>"},
        ),
        AIMessage(content="The answer is 4."),
    ]
    graph = _build_streaming_graph(responses, test_config)

    initial_state: dict[str, Any] = {
        "messages": [HumanMessage(content="what is 2+2")],
        "status_updates": [],
        "correlation_id": "test-corr",
        "budget_usage": {"llm_calls": 0, "tool_calls": 0, "total_tokens": 0},
    }

    chunks = [
        chunk async for chunk in _stream_graph(graph, initial_state, "test-thread-3", "test-corr")
    ]
    body = "".join(chunks)

    # No raw tag anywhere on the wire; the thinking line survived, escaped.
    assert "<think>" not in body
    assert "&lt;think&gt;" in body
    # The final answer is its own content chunk, right before the sentinel.
    assert "The answer is 4." in chunks[-2]
    assert chunks[-1] == "data: [DONE]\n\n"
