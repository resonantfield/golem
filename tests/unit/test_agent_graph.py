"""Tests for golem.agent.graph."""

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage

from golem.agent.graph import REACT_SYSTEM_PROMPT, build_react_graph
from golem.agent.state import BudgetUsage
from golem.config import GolemConfig, TopologyConfig, TopologyLimits
from golem.llm.models import TokenUsage
from golem.tools.registry import ToolRegistry

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_topology_config(**kwargs: Any) -> TopologyConfig:  # noqa: ANN401
    defaults = {
        "display_name": "Test",
        "builder": "react",
        "role_backends": {"default": "test-backend"},
        "limits": TopologyLimits(),
    }
    defaults.update(kwargs)
    return TopologyConfig(**defaults)


def _make_golem_config(project_context_file: Path | None = None) -> GolemConfig:
    return GolemConfig(
        backends={},
        topologies={},
        project_context_file=project_context_file,
    )


def _make_registry() -> ToolRegistry:
    return ToolRegistry()


def _make_router(response_content: str = "Done") -> MagicMock:
    ai_msg = AIMessage(content=response_content)
    token_usage = TokenUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30)
    client = MagicMock()
    client.backend_name = "test-backend"
    client.chat = AsyncMock(return_value=(ai_msg, token_usage))

    router = MagicMock()
    router.get = MagicMock(return_value=client)
    return router


# ---------------------------------------------------------------------------
# Graph structure tests
# ---------------------------------------------------------------------------


def test_build_react_graph_compiles_without_error() -> None:
    graph = build_react_graph(
        registry=_make_registry(),
        router=_make_router(),
        config=_make_topology_config(),
        golem_config=_make_golem_config(),
    )
    assert graph is not None


def test_build_react_graph_selects_default_backend() -> None:
    router = _make_router()
    build_react_graph(
        registry=_make_registry(),
        router=router,
        config=_make_topology_config(),
        golem_config=_make_golem_config(),
    )
    router.get.assert_called_once_with("test-backend")


def test_build_react_graph_loads_project_context(tmp_path: Path) -> None:
    ctx_file = tmp_path / "golem.md"
    ctx_file.write_text("My project context")
    golem_config = _make_golem_config(project_context_file=ctx_file)

    # Patch assemble_system_prompt to capture the call args
    with patch("golem.agent.graph.assemble_system_prompt") as mock_assemble:
        mock_assemble.return_value = "assembled"
        build_react_graph(
            registry=_make_registry(),
            router=_make_router(),
            config=_make_topology_config(),
            golem_config=golem_config,
        )
    mock_assemble.assert_called_once_with(REACT_SYSTEM_PROMPT, "My project context")


def test_build_react_graph_no_project_context_file(tmp_path: Path) -> None:
    golem_config = _make_golem_config(project_context_file=tmp_path / "missing.md")

    with patch("golem.agent.graph.assemble_system_prompt") as mock_assemble:
        mock_assemble.return_value = "assembled"
        build_react_graph(
            registry=_make_registry(),
            router=_make_router(),
            config=_make_topology_config(),
            golem_config=golem_config,
        )
    mock_assemble.assert_called_once_with(REACT_SYSTEM_PROMPT, None)


def test_build_react_graph_no_project_context_none() -> None:
    golem_config = _make_golem_config(project_context_file=None)

    with patch("golem.agent.graph.assemble_system_prompt") as mock_assemble:
        mock_assemble.return_value = "assembled"
        build_react_graph(
            registry=_make_registry(),
            router=_make_router(),
            config=_make_topology_config(),
            golem_config=golem_config,
        )
    mock_assemble.assert_called_once_with(REACT_SYSTEM_PROMPT, None)


# ---------------------------------------------------------------------------
# End-to-end invocation (mocked LLM)
# ---------------------------------------------------------------------------


async def test_graph_ainvoke_returns_final_response() -> None:
    graph = build_react_graph(
        registry=_make_registry(),
        router=_make_router("Final answer"),
        config=_make_topology_config(),
        golem_config=_make_golem_config(),
    )
    usage: BudgetUsage = {"llm_calls": 0, "tool_calls": 0, "total_tokens": 0}
    initial_state = {
        "messages": [HumanMessage(content="What is 2+2?")],
        "status_updates": [],
        "correlation_id": "test-corr",
        "budget_usage": usage,
    }

    result = await graph.ainvoke(
        initial_state, config={"configurable": {"thread_id": "t1"}}
    )

    messages = result["messages"]
    last = messages[-1]
    assert isinstance(last, AIMessage)
    assert last.content == "Final answer"


async def test_graph_ainvoke_increments_llm_calls() -> None:
    graph = build_react_graph(
        registry=_make_registry(),
        router=_make_router("Done"),
        config=_make_topology_config(),
        golem_config=_make_golem_config(),
    )
    usage: BudgetUsage = {"llm_calls": 0, "tool_calls": 0, "total_tokens": 0}
    initial_state = {
        "messages": [HumanMessage(content="Hello")],
        "status_updates": [],
        "correlation_id": "test-corr",
        "budget_usage": usage,
    }

    result = await graph.ainvoke(
        initial_state, config={"configurable": {"thread_id": "t2"}}
    )

    assert result["budget_usage"]["llm_calls"] == 1


async def test_graph_stops_at_budget(tmp_path: Path) -> None:
    """With max_llm_calls=0 the graph should immediately return a budget message."""
    graph = build_react_graph(
        registry=_make_registry(),
        router=_make_router("Never called"),
        config=_make_topology_config(limits=TopologyLimits(max_llm_calls=0)),
        golem_config=_make_golem_config(),
    )
    usage: BudgetUsage = {"llm_calls": 0, "tool_calls": 0, "total_tokens": 0}
    initial_state = {
        "messages": [HumanMessage(content="Hello")],
        "status_updates": [],
        "correlation_id": "test-corr",
        "budget_usage": usage,
    }

    result = await graph.ainvoke(
        initial_state, config={"configurable": {"thread_id": "t3"}}
    )

    last = result["messages"][-1]
    assert isinstance(last, AIMessage)
    assert last.additional_kwargs.get("budget_exhausted") is True
