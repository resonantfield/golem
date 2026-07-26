"""Integration tests: ReAct graph end-to-end with a scripted mock LLM.

These tests drive the full graph loop (agent -> tools -> agent) without
touching a real LLM backend. The mock client returns a scripted sequence
of responses to exercise the tool-call and final-response paths.
"""

from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, HumanMessage

from golem.agent.graph import build_react_graph
from golem.agent.state import BudgetUsage
from golem.config import BackendConfig, GolemConfig, TopologyConfig, TopologyLimits
from golem.tools.registry import ToolRegistry
from tests.conftest import make_scripted_client


def _make_router(responses: list[AIMessage]) -> MagicMock:
    client = make_scripted_client(responses)
    router = MagicMock()
    router.get = MagicMock(return_value=client)
    return router


def _make_golem_config(topology: TopologyConfig) -> GolemConfig:
    backend = BackendConfig(
        url="http://x/v1",
        model_name="m",
        capabilities=frozenset({"text"}),
        server_type="llama-server",
    )
    return GolemConfig(
        backends={"mock": backend},
        topologies={"mock": topology},
        project_context_file=None,
    )


def _initial_state(content: str = "What is 2 + 2?") -> dict:
    usage: BudgetUsage = {"llm_calls": 0, "tool_calls": 0, "total_tokens": 0}
    return {
        "messages": [HumanMessage(content=content)],
        "status_updates": [],
        "correlation_id": "integ-test",
        "budget_usage": usage,
    }


# ---------------------------------------------------------------------------
# Direct final response (no tool calls)
# ---------------------------------------------------------------------------


async def test_graph_direct_response(test_registry: ToolRegistry) -> None:
    topology = TopologyConfig(
        display_name="Test",
        builder="react",
        role_backends={"default": "mock"},
        limits=TopologyLimits(),
    )
    router = _make_router([AIMessage(content="The answer is 4.")])
    graph = build_react_graph(test_registry, router, topology, _make_golem_config(topology))

    result = await graph.ainvoke(_initial_state(), config={"configurable": {"thread_id": "t1"}})

    last = result["messages"][-1]
    assert isinstance(last, AIMessage)
    assert "4" in last.content


# ---------------------------------------------------------------------------
# Tool call -> result -> final response
# ---------------------------------------------------------------------------


async def test_graph_tool_call_then_final_response(
    test_registry: ToolRegistry,
) -> None:
    """LLM calls the calculator, gets result, then returns final answer."""
    topology = TopologyConfig(
        display_name="Test",
        builder="react",
        role_backends={"default": "mock"},
        limits=TopologyLimits(),
    )
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[{"name": "calculator", "args": {"expression": "2+2"}, "id": "tc-1"}],
    )
    final_msg = AIMessage(content="The answer is 4.")

    router = _make_router([tool_call_msg, final_msg])
    graph = build_react_graph(test_registry, router, topology, _make_golem_config(topology))

    result = await graph.ainvoke(
        _initial_state("What is 2+2?"),
        config={"configurable": {"thread_id": "t2"}},
    )

    last = result["messages"][-1]
    assert isinstance(last, AIMessage)
    assert "4" in last.content
    assert result["budget_usage"]["llm_calls"] == 2
    assert result["budget_usage"]["tool_calls"] == 1


# ---------------------------------------------------------------------------
# Source capture is inert for golem-quick (its tools read no URLs)
# ---------------------------------------------------------------------------


async def test_graph_tool_call_leaves_sources_empty(test_registry: ToolRegistry) -> None:
    """A golem-quick tool round accumulates no sources: the calculator reads no
    URLs, so the new sources channel stays empty."""
    topology = TopologyConfig(
        display_name="Test",
        builder="react",
        role_backends={"default": "mock"},
        limits=TopologyLimits(),
    )
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[{"name": "calculator", "args": {"expression": "2+2"}, "id": "tc-1"}],
    )
    final_msg = AIMessage(content="The answer is 4.")
    router = _make_router([tool_call_msg, final_msg])
    graph = build_react_graph(test_registry, router, topology, _make_golem_config(topology))

    result = await graph.ainvoke(
        _initial_state("What is 2+2?"),
        config={"configurable": {"thread_id": "ts"}},
    )

    assert result.get("sources", []) == []


# ---------------------------------------------------------------------------
# Budget enforcement stops the loop
# ---------------------------------------------------------------------------


async def test_graph_budget_enforcement_stops_at_limit(
    test_registry: ToolRegistry,
) -> None:
    """With max_llm_calls=1: first call returns a tool_call, tools run, then
    the second agent call is blocked by budget and returns a budget message."""
    topology = TopologyConfig(
        display_name="Test",
        builder="react",
        role_backends={"default": "mock"},
        limits=TopologyLimits(max_llm_calls=1),
    )
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[{"name": "calculator", "args": {"expression": "1+1"}, "id": "tc-1"}],
    )
    final_msg = AIMessage(content="Should not appear")
    router = _make_router([tool_call_msg, final_msg])

    graph = build_react_graph(test_registry, router, topology, _make_golem_config(topology))
    result = await graph.ainvoke(_initial_state(), config={"configurable": {"thread_id": "t3"}})

    last = result["messages"][-1]
    assert isinstance(last, AIMessage)
    assert last.additional_kwargs.get("budget_exhausted") is True
